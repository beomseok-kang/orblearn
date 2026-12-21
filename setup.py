from setuptools import find_packages, setup

with open("README.md") as f:
    long_description = f.read()

setup(
    name="orblearn",
    version="0.1.0",
    license="MIT",
    author="Beom Seok Kang",
    author_email="bkang@caltech.edu",
    description="Orbital features for e3nn-based equivariant molecular property prediction",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/beomseok-kang/orblearn",
    packages=find_packages(include=["orblearn", "orblearn.*"]),
    package_data={
        "orblearn": ["constants/*.pt"],
        "orblearn.models.equiformer_v3": ["Jd.pt", "LICENSE"],
        "orblearn.models.esen": ["Jd.pt", "LICENSE"],
    },
    python_requires=">=3.11",
    # Lower bounds are the oldest versions tested; requirements.txt pins the versions used for training.
    install_requires=[
        "torch>=2.4",
        "torch-geometric>=2.6",
        "torch-scatter>=2.1",
        "torch-cluster>=1.6",
        "e3nn>=0.6",
        "numpy",
        "h5py",
        "pydantic>=2",
    ],
    extras_require={
        "xtb": ["tblite==0.4.0"],
        "test": ["pytest"],
    },
)
