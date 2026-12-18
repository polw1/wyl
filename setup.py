from setuptools import setup

setup(
    name="wyl",
    author="polw@live.com",
    license="MIT",
    version="0.1.0",
    description="Identify the language of three or more words with a compact character CNN.",
    python_requires=">=3.11",
    packages=["wyl", "wyl.data"],
    package_dir={"wyl": "."},
    package_data={
        "wyl": ["checkpoints/epoch-*.pt"],
        "wyl.data": ["languages.json", "vocabulary.json"],
    },
    install_requires=["torch>=2.6", "duckdb>=1.5,<1.6"],
    extras_require={"prepare": ["PyICU==2.17"]},
    entry_points={"console_scripts": ["wyl=wyl.model:main"]},
)
