# vexeed

<div align="center">
<img src="docs/assets/logo.png" width="300" alt="vexeed logo">
</div>

Coverage-guided, mutation-based testing for machine-learning models.
vexeed mutates seed inputs, runs the model in an isolated Docker container,
measures activation coverage, and records unexpected prediction changes as
defect candidates, tracked in MLflow and reviewed in a Streamlit dashboard.

**Documentation: <https://fraunhofer-iais.github.io/vexeed/>**

- [Installation](https://fraunhofer-iais.github.io/vexeed/get-started/installation/)
- [Quickstart](https://fraunhofer-iais.github.io/vexeed/get-started/quickstart/)
- [Contributing](https://fraunhofer-iais.github.io/vexeed/contributing/)

## Acknowledgement

vexeed was developed at [Fraunhofer IAIS](https://www.iais.fraunhofer.de/).

This work was supported by the Ministry of Economic Affairs, Industry, Climate Action and Energy of the State of North Rhine-Westphalia as part of the flagship project [ZERTIFIZIERTE KI](https://www.zertifizierte-ki.de/).

## License

vexeed is licensed under the [Apache License 2.0](LICENSE).
