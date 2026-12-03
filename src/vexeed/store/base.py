"""Artifact stores (data, OCI images, models) and shared data specs."""

from __future__ import annotations

import hashlib
import os
import re
import tarfile
from abc import ABC, abstractmethod
from datetime import datetime
from io import BytesIO
from shutil import copy
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlparse

import docker
from docker.errors import APIError
from docker.models.images import Image as OCImage
from minio import Minio
from minio.error import S3Error
from pydantic import Field, model_validator
from sql_metadata import Parser
from sqlalchemy import select
from urllib3.exceptions import MaxRetryError
from urllib3.response import HTTPResponse
from zstandard import ZstdCompressor, ZstdDecompressor

from vexeed.store.sql.duckdb import sql_to_df
from vexeed.store.sql.metadata import (
    SCHEMA as STORE_SCHEMA,
)
from vexeed.store.sql.metadata import (
    Base,
    BuildfileMD,
    ContainerImageMD,
    DataArtifactMD,
    DataAtomMD,
    ModelMD,
    ObjectTag,
)
from vexeed.store.sql.session import Session, get_artifacts_from_sql
from vexeed.utils.env_reader import config
from vexeed.utils.helper import PATTERNS, get_s3_config, identifier_to_uuid
from vexeed.utils.strict_model import StrictSpec

if TYPE_CHECKING:
    from vexeed.utils.data_artifacts import DataArtifact


# ── Shared Data Specs ──────────────────────────────────────────────────
# Canonical definitions used by all campaigns, the seed pool, and the store itself.


class DataQuerySpec(StrictSpec):
    """A reference to data in the store (e.g., a SQL query)."""

    type: Literal["sql"] = Field(default="sql", description="Type of data reference.")
    value: str = Field(min_length=1, description="SQL query or data store reference path.")

    @model_validator(mode="after")
    def validate_sql(self):
        """Ensures SQL queries are parseable."""
        if self.type == "sql":
            try:
                _ = Parser(self.value)
            except ValueError as e:
                raise ValueError(
                    f"Failed to parse SQL query: {str(e)}. Please provide a valid SQL query."
                )
        return self


class DataSpec(StrictSpec):
    """Specification of how to retrieve model inputs and corresponding labels.
    Supports one or multiple queries per role."""

    input_data: DataQuerySpec | list[DataQuerySpec] = Field(
        description="Query (or queries) that retrieve model input data.",
    )
    label_data: DataQuerySpec | list[DataQuerySpec] | None = Field(
        default=None,
        description="Query (or queries) that retrieve label data. "
        "May be omitted when labels are not required (e.g. coverage initialization).",
    )


# ── Store Classes ──────────────────────────────────────────────────────


class Store(ABC):
    """Base class for the various store types.

    Provides common functionality for managing storage backends and object retrieval.
    """

    def __init__(self, root_uri: str | None = None, domain: str | None = None) -> None:
        """Initialises the base Store object.

        Parses the root URI to determine the storage backend and sets up the database
        session for metadata storage.

        Args:
            root_uri (str | None): The root URI specifying the storage backend connection.
                If None, the store will attempt to use S3 if S3 configuration is present,
                or default to the local filesystem.
            domain (str | None): The domain or namespace under which the objects are
                stored. Can be used to logically group objects.
        """
        super().__init__()
        self._domain = domain
        self._scheme = "file"
        self._root_path = os.path.join(os.getcwd(), "artifacts")
        self._s3 = {"client": None, "bucket": None, "netloc": None}
        self.__parse_root_uri__(root_uri)
        self._dbsession = Session()
        self._dbsession.create_schema(STORE_SCHEMA)
        self._objectType = None
        Base.metadata.create_all(self._dbsession.engine)

    def __parse_root_uri__(self, root_uri: str | None) -> None:
        """Parses the root URI and configures the storage backend.

        If the root URI is None and S3 configuration is present, sets up an S3 client.
        Otherwise, parses the root URI to determine the storage backend scheme.

        Args:
            root_uri (str | None): The root URI specifying the storage backend connection.
                Supported schemes are ``file``, ``s3``, and ``registry``. If None, the
                store will attempt to use S3 if S3 configuration is present, or default
                to the local filesystem.

        Raises:
            AssertionError: If the file URI contains a netloc component.
            RuntimeError: If the bucket name is invalid, registry access is attempted,
                or the scheme is unsupported.
        """
        if root_uri is None:
            if all(f"S3_{e}" in config for e in ["HOST", "USERID", "PASSWORD", "BUCKET"]):
                self.__setup_s3__()
            return
        mtc = urlparse(root_uri, scheme="file")
        if mtc.scheme == "file":
            assert mtc.netloc == "", "Invalid file path or missing scheme for store root uri"
            self._root_path = os.path.abspath(mtc.path)
        elif mtc.scheme == "s3":
            bucket = mtc.path
            if re.match(r"/([a-z0-9][a-z0-9-]{1,61}[a-z0-9])") is None:
                raise RuntimeError("Invalid or no bucket name specified")
            bucket = bucket[1:]  # drop the leading '/'
            self.__setup_s3__(mtc.hostname, mtc.port, mtc.username, mtc.password, bucket)
        elif mtc.scheme == "registry":
            raise RuntimeError("Access to docker registry not implemented yet.")
        else:
            raise RuntimeError(
                f"Unsupported or invalid scheme '{mtc.scheme}' for storage backend connection."
            )

    def update_root_path(self, subdir: str) -> None:
        """Updates the root path by appending a subdirectory.

        Args:
            subdir (str): The subdirectory name to append to the current root path.
        """
        self._root_path += ("/" if self._root_path else "") + subdir

    def __setup_s3__(
        self,
        host: str | None = None,
        port: str | None = None,
        userid: str | None = None,
        password: str | None = None,
        bucket: str | None = None,
        secure: bool | None = None,
    ) -> None:
        """Initialises the Minio S3 client for the S3 storage backend.

        Sets up the S3 client and validates the connection to the S3 endpoint.

        Args:
            host (str | None): The S3 endpoint host. Defaults to ``S3_HOST`` from
                configuration if None.
            port (str | None): The S3 endpoint port. Defaults to ``S3_PORT`` from
                configuration if None.
            userid (str | None): The S3 access key ID. Defaults to ``S3_USERID`` from
                configuration if None.
            password (str | None): The S3 secret access key. Defaults to ``S3_PASSWORD``
                from configuration if None.
            bucket (str | None): The name of the S3 bucket to use. Defaults to
                ``S3_BUCKET`` from configuration if None.
            secure (bool | None): Whether to use a secure (SSL/TLS) connection. Defaults
                to ``S3_SECURE`` from configuration, or True if None.

        Raises:
            AssertionError: If the bucket name is not specified.
            RuntimeError: If the connection to the S3 endpoint fails.
        """
        bucket = config.get("S3_BUCKET") if bucket is None else bucket
        assert bucket is not None, "Missing parameter 'bucket' for access to s3 storage backend."
        s3_conf = get_s3_config(host, port, userid, password, secure)
        s3_client = Minio(
            endpoint=s3_conf["host"],
            access_key=s3_conf["userid"],
            secret_key=s3_conf["password"],
            secure=s3_conf["secure"],
        )
        try:
            s3_client.list_buckets()
        except MaxRetryError as e:
            raise RuntimeError(f"Failed to connect to s3 endpoint at {s3_conf['host']}: {str(e)}")

        self._scheme = "s3"
        self._root_path = ""
        self._s3["client"] = s3_client
        self._s3["bucket"] = bucket
        self._s3["netloc"] = s3_conf["host"]

    @abstractmethod
    def add(self, item, **kwargs) -> bool:
        """Adds an item to the store.

        Must be implemented by subclasses to handle the addition of items.

        Args:
            item: The item to add to the store. The type and structure depend on the
                specific store implementation.
            **kwargs: Additional keyword arguments specific to the store implementation.

        Returns:
            bool: True if the item was added to the store; False if the item was already
                present.

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """

    def get(
        self,
        name: str,
        hash: str | None = None,
        domain: str | None = None,
        tag: str | None = None,
    ):
        """Retrieves an object from the store based on its name, hash, domain, or tag.

        If both ``hash`` and ``tag`` are None, defaults to retrieving the latest version.

        Args:
            name (str): The name of the object to retrieve.
            hash (str | None): The unique hash of the object. If provided, retrieves the
                specific version. Defaults to None.
            domain (str | None): The domain or namespace of the object. If None, uses
                the store's domain. Defaults to None.
            tag (str | None): The tag associated with the object. If ``"latest"`` or not
                specified, retrieves the most recent version. Defaults to None.

        Returns:
            The metadata of the retrieved object, or None if no matching object is found.

        Raises:
            AssertionError: If the object type has not been set or if the domain is
                missing.
        """
        assert self._objectType is not None, "Object type has not been set."
        domain = self._domain if domain is None else domain
        assert domain is not None, "Object domain is missing."

        if hash is None and tag is None:
            return self.get(name, domain=domain, tag="latest")

        if hash is None and tag != "latest":
            hash = self._eval_statement(
                select(ObjectTag).filter_by(domain=domain, name=name, tag=tag)
            )
            if hash is None:
                return None

        if hash is not None:
            stmt = select(self._objectType).filter_by(domain=domain, name=name, hash=hash)
        elif tag == "latest":
            # find newest version of object
            stmt = (
                select(self._objectType)
                .filter_by(domain=domain, name=name)
                .order_by(self._objectType.registration_date.desc())
            )
        return self._eval_statement(stmt)

    def _eval_statement(self, stmt):
        """Evaluates an SQLAlchemy statement and returns the first result.

        Args:
            stmt: The SQLAlchemy statement to execute.

        Returns:
            The first result of the executed statement, or None if no result is found.
        """
        try:
            result = self._dbsession._session.execute(stmt)
            return next(result)._data[0]
        except StopIteration:
            return None

    @property
    def root_path(self) -> str:
        """The root path of the local storage."""
        return self._root_path


class DataStore(Store):
    """Manages data artifacts in the data store.

    Extends the base Store class to specifically handle data artifacts, including
    adding new artifacts and retrieving them.
    """

    def __init__(self, root_uri: str | None = None, domain: str | None = None) -> None:
        """Initialises the DataStore.

        Sets up the storage backend and configures it for data artifacts.

        Args:
            root_uri (str | None): The root URI specifying the storage backend connection.
                If None, the store will attempt to use S3 if S3 configuration is present,
                or default to the local filesystem.
            domain (str | None): The domain or namespace under which data artifacts are
                stored.
        """
        super().__init__(root_uri, domain)
        self._objectType = DataArtifactMD
        self.update_root_path(DataArtifactMD.__tablename__ + "s")

    def add(self, item: DataArtifact, **kwargs) -> bool:
        """Adds a data artifact to the data store.

        If the artifact already exists in the store, it will not be added again.

        Args:
            item (DataArtifact): The data artifact to add to the store.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            bool: True if the artifact was added; False if the artifact already exists.

        Raises:
            RuntimeError: If an invalid or unsupported storage backend scheme is used.
        """
        artifact_md = self.get(**item.uuid)
        if artifact_md is not None:
            return False
        artifact_md = item.metadata

        hash_obj = hashlib.sha256()
        hash_obj.update(artifact_md.name.encode())
        hash_obj.update(artifact_md.domain.encode())

        artifact_path = os.path.join(self._root_path, item.subfolder, hash_obj.hexdigest())
        if self._scheme == "file":
            os.makedirs(artifact_path, exist_ok=True)
            for atom_hash, name, data in item.atoms():
                atom_path = os.path.join(artifact_path, atom_hash)
                if not os.path.exists(atom_path):
                    with open(atom_path, "wb") as f:
                        f.write(data)
                artifact_md.atoms.append(DataAtomMD(hash=atom_hash, name=name))
            artifact_md.uri = f"file://{artifact_path}"
        elif self._scheme == "s3":
            client: Minio = self._s3["client"]
            for atom_hash, name, data in item.atoms():
                atom_path = os.path.join(artifact_path, atom_hash)
                try:
                    client.stat_object(self._s3["bucket"], atom_path)
                except S3Error as e:
                    if e.code == "NoSuchKey":
                        client.put_object(self._s3["bucket"], atom_path, BytesIO(data), len(data))
                    else:
                        raise e
                artifact_md.atoms.append(DataAtomMD(hash=atom_hash, name=name))
            artifact_md.uri = f"s3://{self._s3['netloc']}/{self._s3['bucket']}/{artifact_path}"
        else:
            raise RuntimeError(
                f"Invalid or unsupported scheme '{self._scheme}' for data artifact store."
            )
        artifact_md.registration_date = datetime.now()
        parent = self.get(name=artifact_md.name, domain=artifact_md.domain, tag="latest")
        artifact_md.parent = None if parent is None else parent.hash
        self._dbsession.add(artifact_md)
        self._dbsession.commit()
        return True

    def get_data(self, spec: DataQuerySpec):
        """Retrieves data and artifact metadata for the given query specification.

        Args:
            spec (DataQuerySpec): The data query specification.

        Returns:
            tuple[pd.DataFrame, list]: A tuple containing the query result as a
                DataFrame and the list of resolved artifact names.
        """
        query, artifacts = self.resolve_tables(spec.value)
        return sql_to_df(query), artifacts

    def resolve_artifact(self, name: str) -> tuple:
        """Resolves an artifact atom name to its path components and metadata.

        Args:
            name (str): The name of the artifact atom in the format
                ``artifact_name.atom_name``.

        Returns:
            tuple: A tuple of ``(art_name, atom_name, metadata)``.

        Raises:
            AssertionError: If the name format is invalid.
            RuntimeError: If the artifact cannot be found in the store.
        """
        mtc = re.match(f"^([\\w.-/:@]+)\\.({PATTERNS['name']})$", name)
        assert mtc is not None, f"Invalid name for artifact atom: '{name}'"
        art_name, atom_name = mtc.group(1), mtc.group(2)
        md = self.get(**identifier_to_uuid(art_name))
        if md is None:
            raise RuntimeError(f"Failed to find artifact '{name}' in data artifact store.")
        return art_name, atom_name, md

    def resolve_tables(self, query: str) -> tuple:
        """Resolves table artifact names within a SQL query to data object paths.

        Replaces artifact references in the query with ``read_parquet`` calls pointing
        to the resolved file paths.

        Args:
            query (str): The SQL query containing the table artifact names.

        Returns:
            tuple[str, list[str]]: A tuple containing the modified SQL query and a
                sorted list of fully qualified artifact names.

        Raises:
            RuntimeError: If the SQL query cannot be parsed.
        """
        try:
            query_md = Parser(query)
        except ValueError as e:
            raise RuntimeError(f"Failed to parse SQL query: {str(e)}")
        artifacts = []
        for name in query_md.tables:
            if re.match(r"^sources\[[0-9]+\]$", name):
                continue
            art_name, table_name, md = self.resolve_artifact(name)
            artifacts.append(md.full_name)
            rgx = re.compile(f'("{art_name}"|{art_name})\\.("{table_name}"|{table_name})?')
            query = rgx.sub(f"read_parquet('{md.atom_uri(table_name)}')", query)
        query = re.sub(r"s3://[^/]+/", "s3://", query)
        query = re.sub(r"\bsources\[([0-9]+)\]", r"source_table_\1", query)
        artifacts = sorted(set(artifacts))
        return query, artifacts

    def get_data_fingerprint(self, sql_query: str) -> str:
        """Returns a stable fingerprint for data based on the SQL query and artifact metadata.

        Uses artifact metadata hashes rather than hashing the actual data, making this
        operation lightweight and deterministic.

        Args:
            sql_query (str): The SQL query defining the data.

        Returns:
            str: A 16-character hexadecimal SHA256 hash representing this data.

        Raises:
            RuntimeError: If an artifact referenced in the query cannot be found.
            ValueError: If an artifact name is invalid.
            AssertionError: If an artifact identifier format is invalid.
        """
        # Extract artifact references from SQL
        artifacts = get_artifacts_from_sql(sql_query)

        # Get artifact hashes from metadata store
        artifact_hashes = []
        for artifact_name in sorted(artifacts):  # Sort for consistency
            md = self.get(**identifier_to_uuid(artifact_name))
            if md is None:
                raise RuntimeError(
                    f"Failed to find artifact '{artifact_name}' in data artifact store."
                )
            artifact_hashes.append(md.hash)

        # Normalize the SQL query (remove whitespace variations)
        normalized_query = " ".join(sql_query.split())

        # Combine query + artifact hashes
        fingerprint_input = f"{normalized_query}|{'|'.join(sorted(artifact_hashes))}"

        return hashlib.sha256(fingerprint_input.encode()).hexdigest()[:16]


class OCIStore(Store):
    """Provides access to a container image (OCI format) store or repository.

    Extends the base Store class to handle container images, supporting operations
    such as adding images to the store and loading them into the local Docker cache.
    """

    def __init__(self, root_uri: str | None = None, domain: str | None = None) -> None:
        """Initialises the OCIStore for container images.

        Args:
            root_uri (str | None): The root URI specifying the storage backend connection.
                If None, the store will attempt to use S3 if S3 configuration is present,
                or default to the local filesystem.
            domain (str | None): The domain or namespace under which container images are
                stored.
        """
        super().__init__(root_uri, domain)
        self._objectType = ContainerImageMD
        self.update_root_path(ContainerImageMD.__tablename__ + "s")

    def add(self, item, **kwargs) -> bool:
        """Adds a container image to the OCI store.

        If the image already exists, it will not be added again. If a
        ``buildfile_hash`` is provided and was not yet associated with the existing
        image, the hash is registered to reduce future build times.

        Args:
            item: The container image artifact to add to the store.
            **kwargs: Additional keyword arguments:

                - **buildfile_hash** (str): The hash of the buildfile used to create

                  the image.

        Returns:
            bool: True if the image was added; False if the image already exists.

        Raises:
            RuntimeError: If an unsupported storage backend scheme is used.
        """
        artifact_md = self.get(**item.uuid)
        if artifact_md is not None:
            buildfile_hash = kwargs.get("buildfile_hash", None)
            if buildfile_hash is not None and self.find_image(buildfile_hash) is None:
                # It's possible that different buildfiles yield identical images.
                # We register all their hashes to reduce image build times as much as possible.
                artifact_md.buildfiles.append(BuildfileMD(hash=buildfile_hash))
                self._dbsession.commit()
            return False
        artifact_md = item.metadata
        artifact_path = os.path.join(self._root_path, artifact_md.hash)
        if self._scheme == "file":
            # Ensure the (possibly not-yet-created) store directory tree exists before
            # writing — unlike DataStore/ModelStore, nothing else creates it beforehand.
            os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
            with open(artifact_path, "wb") as fh:
                with ZstdCompressor().stream_writer(fh) as zstd:
                    for chunk in item.image.save():
                        zstd.write(chunk)
            artifact_md.uri = f"file://{artifact_path}"
        elif self._scheme == "s3":
            client: Minio = self._s3["client"]
            try:
                client.stat_object(self._s3["bucket"], artifact_path)
            except S3Error as e:
                if e.code == "NoSuchKey":
                    with NamedTemporaryFile(mode="wb", delete=False) as tmpfile:
                        tmpfname = tmpfile.name
                        with ZstdCompressor().stream_writer(tmpfile) as zstd:
                            for chunk in item.image.save():
                                zstd.write(chunk)
                    try:
                        tmpfsize = os.path.getsize(tmpfname)
                        with open(tmpfname, "rb") as fh:
                            client.put_object(self._s3["bucket"], artifact_path, fh, tmpfsize)
                    finally:
                        os.remove(tmpfname)
                else:
                    raise e
            artifact_md.uri = f"s3://{self._s3['netloc']}/{self._s3['bucket']}/{artifact_path}"
        artifact_md.registration_date = datetime.now()
        if "buildfile_hash" in kwargs:
            artifact_md.buildfiles = [BuildfileMD(hash=kwargs["buildfile_hash"])]
        self._dbsession.add(artifact_md)
        self._dbsession.commit()
        return True

    def find_image(self, buildfile_hash: str) -> ContainerImageMD | None:
        """Finds a container image associated with a specific buildfile hash.

        Args:
            buildfile_hash (str): The hash of the buildfile to search for.

        Returns:
            ContainerImageMD | None: The container image metadata if found; otherwise
                None.
        """
        stmt = select(BuildfileMD).filter_by(hash=buildfile_hash)
        md: BuildfileMD = self._eval_statement(stmt)
        if md is not None:
            return self.get(name=md.img_name, domain=md.img_domain, hash=md.img_hash)
        return None

    def load(
        self,
        name: str,
        hash: str | None = None,
        domain: str | None = None,
        tag: str | None = None,
    ) -> None:
        """Loads a container image from the store into the local Docker cache.

        If the image is already in the local Docker cache, this method does nothing.

        Args:
            name (str): The name of the container image to load.
            hash (str | None): The unique hash of the image. If provided, loads the
                specific version. Defaults to None.
            domain (str | None): The domain or namespace of the image. If None, uses
                the store's domain. Defaults to None.
            tag (str | None): The tag associated with the image. If ``"latest"`` or
                not specified, loads the most recent version. Defaults to None.

        Raises:
            RuntimeError: If the image cannot be found in the store.
        """
        image_md = self.get(name, hash, domain, tag)
        if image_md is None:
            raise RuntimeError(f"Failed to find image with id = {hash}.")

        # Always define the client before any branch uses it
        docker_client = docker.from_env(timeout=3600)
        try:
            next(img for img in docker_client.images.list() if img.id[7:] == image_md.hash)
            return
        except StopIteration:
            pass

        if image_md.uri.startswith("file://"):
            # load image from file
            with open(image_md.uri[7:], "rb") as fh:
                with ZstdDecompressor().stream_reader(fh) as zstd:
                    image = docker_client.images.load(zstd.read())[0]
                    image.tag(image_md.name)
        elif image_md.uri.startswith("s3://"):
            # load image from S3 storage
            s3_client: Minio = self._s3["client"]
            image_path = re.sub(r"^s3://[^/]+/[^/]+/", "", image_md.uri)
            response: HTTPResponse = s3_client.get_object(self._s3["bucket"], image_path)
            try:
                with ZstdDecompressor().stream_reader(response.data) as zstd:
                    image = docker_client.images.load(zstd.read())[0]
                    image.tag(image_md.name)
            finally:
                response.close()
                response.release_conn()
        else:
            docker_client.images.pull(image_md.name)


class OCIArtifact:
    """Represents an OCI artifact, wrapping a Docker image object."""

    def __init__(self, image: OCImage) -> None:
        """Initialises the OCIArtifact with a Docker image.

        Args:
            image (OCImage): The Docker image object to wrap.
        """
        self.image = image
        repo_tags = self.image.attrs.get("RepoTags") or []
        full_name = repo_tags[0] if repo_tags else ""
        base_name = re.sub(r":.+$", "", full_name)
        self.metadata = ContainerImageMD(
            name=base_name,
            domain=config.get("DOMAIN", "localhost"),
            hash=self.image.id.replace("sha256:", ""),
        )

    @property
    def id(self) -> str:
        """Short hash of the Docker image, without the ``sha256:`` prefix."""
        return self.metadata.hash

    @property
    def uuid(self) -> dict[str, str]:
        """UUID representation of this image's metadata."""
        return self.metadata.uuid


def pull_image(base_image: str) -> str:
    """Pulls a base image from a Docker registry.

    Args:
        base_image (str): The repository/tag or digest to pull.

    Returns:
        str: The RepoDigest of the downloaded image.

    Raises:
        RuntimeError: If the image pull fails due to a Docker API error.
    """
    client = docker.from_env()
    try:
        image = client.images.pull(base_image)
        return image.attrs["RepoDigests"][-1]
    except APIError as e:
        raise RuntimeError(f"pull_image() - failed to pull base image.\n\t{e.explanation}") from e


class ModelStore(Store):
    """Provides access to a machine learning model store.

    Extends the base Store class to manage ML models, including adding models to the
    store and loading them from the store.
    """

    def __init__(self, root_uri: str | None = None, domain: str | None = None) -> None:
        """Initialises the ModelStore.

        Sets up the storage backend and configures it for machine learning models.

        Args:
            root_uri (str | None): The root URI specifying the storage backend connection.
                If None, the store will attempt to use S3 if S3 configuration is present,
                or default to the local filesystem.
            domain (str | None): The domain or namespace under which models are stored.
        """
        super().__init__(root_uri, domain)
        self._objectType = ModelMD
        self.update_root_path(ModelMD.__tablename__ + "s")

    def add(self, item, **kwargs) -> bool:
        """Adds a machine learning model to the model store.

        If the model already exists in the store, it will not be added again.

        Args:
            item: The model to add to the store.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            bool: True if the model was added; False if the model already exists.

        Raises:
            AssertionError: If the model URI does not start with ``file://``.
            RuntimeError: If an invalid or unsupported storage backend scheme is used.
        """
        model_md = self.get(**item.uuid)
        if model_md is not None:
            return False
        model_md = item.metadata
        assert model_md.uri.startswith("file://"), "Invalid model uri"
        src_uri = model_md.uri[7:]

        hash_obj = hashlib.sha256()
        hash_obj.update(model_md.name.encode())
        hash_obj.update(model_md.domain.encode())

        model_path = os.path.join(self._root_path, hash_obj.hexdigest())
        if self._scheme == "file":
            # os.makedirs(..., exist_ok=True) also creates any missing parent
            # directories (e.g. a not-yet-created artifacts/models/ root), unlike
            # the previous os.mkdir() + FileExistsError guard.
            os.makedirs(model_path, exist_ok=True)
            model_path = os.path.join(model_path, model_md.hash)
            if not os.path.exists(model_path):
                copy(src_uri, model_path)
            model_md.uri = f"file://{model_path}"
        elif self._scheme == "s3":
            client: Minio = self._s3["client"]
            model_path = os.path.join(model_path, model_md.hash)
            try:
                client.stat_object(self._s3["bucket"], model_path)
            except S3Error as e:
                if e.code == "NoSuchKey":
                    file_size = os.path.getsize(src_uri)
                    with open(src_uri, "rb") as fh:
                        client.put_object(self._s3["bucket"], model_path, fh, file_size)
                else:
                    raise e
            model_md.uri = f"s3://{self._s3['netloc']}/{self._s3['bucket']}/{model_path}"
        else:
            raise RuntimeError(
                f"Invalid or unsupported scheme '{self._scheme}' for data artifact store."
            )
        model_md.registration_date = datetime.now()
        parent = self.get(name=model_md.name, domain=model_md.domain, tag="latest")
        model_md.parent = None if parent is None else parent.hash
        self._dbsession.add(model_md)
        self._dbsession.commit()
        return True

    def load(
        self,
        name: str,
        dest: str,
        hash: str | None = None,
        domain: str | None = None,
        tag: str | None = None,
    ) -> ModelMD:
        """Loads a model from the store to a destination directory.

        Args:
            name (str): The name of the model to load.
            dest (str): The destination directory where the model files will be
                extracted.
            hash (str | None): The unique hash of the model. If provided, loads the
                specific version. Defaults to None.
            domain (str | None): The domain or namespace of the model. If None, uses
                the store's domain. Defaults to None.
            tag (str | None): The tag associated with the model. If ``"latest"`` or not
                specified, loads the most recent version. Defaults to None.

        Returns:
            ModelMD: The metadata of the loaded model.

        Raises:
            RuntimeError: If the model cannot be found in the store, or if an invalid
                or unsupported storage backend scheme is encountered.
        """
        model_md = self.get(name, domain=domain, hash=hash, tag=tag)
        if model_md is None:
            postfix = ""
            if hash is not None:
                postfix = f"@sha256:{hash}"
            elif tag is not None:
                postfix = f":{tag}"
            raise RuntimeError(f"Failed to find model '{domain}/{name}{postfix}' in store.")
        uri = model_md.uri
        if uri.startswith("file://"):
            # load model from file
            with tarfile.open(uri[7:], mode="r:") as tar:
                tar.extractall(dest)
        elif uri.startswith("s3://"):
            s3_client: Minio = self._s3["client"]
            model_path = re.sub(r"^s3://[^/]+/[^/]+/", "", model_md.uri)
            response: HTTPResponse = s3_client.get_object(self._s3["bucket"], model_path)
            try:
                with tarfile.open(fileobj=BytesIO(response.data)) as tar:
                    tar.extractall(dest)
            finally:
                response.close()
                response.release_conn()
        else:
            raise RuntimeError("Invalid or unsupported scheme for model store.")
        return model_md