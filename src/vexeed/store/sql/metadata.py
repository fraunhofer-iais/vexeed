"""SQLAlchemy ORM models for artifact-store metadata."""

from __future__ import annotations

import datetime
from typing import Dict, List

from sqlalchemy import Column, ForeignKeyConstraint, String, Table
from sqlalchemy.orm import Mapped, declarative_base, mapped_column, relationship

from vexeed.utils.helper import full_name

SCHEMA = "internal/stores"
Base = declarative_base()


class ObjectTag(Base):
    """The list of all tags that have been given for any objects.

    Attributes:
        domain (str): Primary key component representing the domain.
        name (str): Primary key component representing the name.
        tag (str): Primary key component representing the tag.
        hash (str): The hash associated with the tagged object.
    """

    __tablename__ = "object_tags"
    __table_args__ = {"schema": SCHEMA}

    domain: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(primary_key=True)
    tag: Mapped[str] = mapped_column(primary_key=True)

    hash: Mapped[str] = mapped_column()


atom_artifact_table = Table(
    "atom_artifact_association",
    Base.metadata,
    Column("art_domain", String, primary_key=True),
    Column("art_name", String, primary_key=True),
    Column("art_hash", String, primary_key=True),
    Column("atom_name", String, primary_key=True),
    Column("atom_hash", String, primary_key=True),
    ForeignKeyConstraint(
        ["art_domain", "art_name", "art_hash"],
        [
            f"{SCHEMA}.data_artifact.domain",
            f"{SCHEMA}.data_artifact.name",
            f"{SCHEMA}.data_artifact.hash",
        ],
    ),
    ForeignKeyConstraint(
        ["atom_name", "atom_hash"],
        [
            f"{SCHEMA}.data_atom.name",
            f"{SCHEMA}.data_atom.hash",
        ],
    ),
    schema=SCHEMA,
)


class DataAtomMD(Base):
    """Represents a data atom (e.g., an image) that is part of a data artifact.

    Attributes:
        name (str): Atom name, e.g., "example.jpg". Acts as a primary key.
        hash (str): Hash of the atom. Acts as a primary key.
    """

    __tablename__ = "data_atom"
    __table_args__ = {"schema": SCHEMA}

    name: Mapped[str] = mapped_column(primary_key=True)
    hash: Mapped[str] = mapped_column(primary_key=True)


class ArtifactBase(Base):
    """An abstract declarative base for common artifact metadata.

    Attributes:
        domain (str): The domain of the artifact.
        name (str): The name of the artifact, formatted as <path>/<to>/<art>.
        hash (str): The hash of the artifact, unique identifier.
        parent (str | None): The parent artifact if applicable.
        uri (str): The URI of the artifact storage.
        registration_date (datetime.datetime): The registration date of the artifact.
    """

    __abstract__ = True
    __table_args__ = {"schema": SCHEMA}

    domain: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(primary_key=True)
    hash: Mapped[str] = mapped_column(primary_key=True)

    parent: Mapped[str | None] = mapped_column()
    uri: Mapped[str] = mapped_column()
    registration_date: Mapped[datetime.datetime] = mapped_column()

    @property
    def full_name(self) -> str:
        """The fully qualified artifact name."""
        return full_name(name=self.name, domain=self.domain, hash=self.hash)

    @property
    def uuid(self) -> Dict[str, str]:
        """The identifying ``name``/``domain``/``hash`` fields."""
        return {"name": self.name, "domain": self.domain, "hash": self.hash}


class DataArtifactMD(ArtifactBase):
    """Represents the database metadata of a data artifact.

    Attributes:
        atoms (List[DataAtomMD]): Data atoms belonging to this artifact version.
        type (int): The type of the data artifact.
    """

    __tablename__ = "data_artifact"

    atoms: Mapped[List[DataAtomMD]] = relationship(secondary=atom_artifact_table)
    type: Mapped[int] = mapped_column()

    def atom_uri(self, atom_name: str) -> str:
        """Returns the URI of a specific atom within the artifact.

        Args:
            atom_name (str): Name of the atom to look up.

        Returns:
            str: The full URI to the atom.

        Raises:
            RuntimeError: If the atom cannot be found.
        """
        try:
            atom_hash = next(a.hash for a in self.atoms if a.name == atom_name)
        except StopIteration:
            raise RuntimeError(f"Failed to find atom '{self.name}.{atom_name}' in store.")
        return f"{self.uri}/{atom_hash}"


class ContainerImageMD(ArtifactBase):
    """Represents the database metadata of a container image.

    Attributes:
        buildfiles (List[BuildfileMD]): Buildfiles associated with the container image.
        models (List[ModelMD]): Models associated with the container image.
    """

    __tablename__ = "container_image"

    buildfiles: Mapped[List["BuildfileMD"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )
    models: Mapped[List["ModelMD"]] = relationship(back_populates="image")


class BuildfileMD(Base):
    """Represents the database metadata of a container image buildfile.

    Attributes:
        hash (str): A unique identifier for the buildfile.
        img_domain (str): The domain of the associated container image.
        img_name (str): The name of the associated container image.
        img_hash (str): The hash of the associated container image.
    """

    __tablename__ = "buildfile"

    hash: Mapped[str] = mapped_column(primary_key=True)
    img_domain: Mapped[str] = mapped_column()
    img_name: Mapped[str] = mapped_column()
    img_hash: Mapped[str] = mapped_column()

    image: Mapped[ContainerImageMD] = relationship(back_populates="buildfiles")
    __table_args__ = (
        ForeignKeyConstraint(
            ["img_domain", "img_name", "img_hash"],
            [
                f"{SCHEMA}.container_image.domain",
                f"{SCHEMA}.container_image.name",
                f"{SCHEMA}.container_image.hash",
            ],
        ),
        {"schema": SCHEMA},
    )


class ModelMD(ArtifactBase):
    """Represents the database metadata of an ML model."""

    __tablename__ = "model"

    img_domain: Mapped[str] = mapped_column()
    img_name: Mapped[str] = mapped_column()
    img_hash: Mapped[str] = mapped_column()
    image: Mapped[ContainerImageMD] = relationship(back_populates="models")
    __table_args__ = (
        ForeignKeyConstraint(
            ["img_domain", "img_name", "img_hash"],
            [
                f"{SCHEMA}.container_image.domain",
                f"{SCHEMA}.container_image.name",
                f"{SCHEMA}.container_image.hash",
            ],
        ),
        {"schema": SCHEMA},
    )

    @property
    def image_uuid(self) -> Dict[str, str]:
        """Returns the uuid of the container image used to deploy this model.

        Returns:
            Dict[str, str]: Dictionary with ``name``, ``domain``, and ``hash``.
        """
        return {"name": self.img_name, "domain": self.img_domain, "hash": self.img_hash}

    @image_uuid.setter
    def image_uuid(self, val: Dict[str, str]):
        self.img_name = val["name"]
        self.img_domain = val["domain"]
        self.img_hash = val["hash"]
