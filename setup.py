from setuptools import find_packages, setup

setup(
    name="grayai-hydra-template",
    version="0.15.0",
    python_requires=">=3.10",
    install_requires=[
        "grayai==0.14.0",
        "accelerate>=1.6,<2",
        "torchvision>=0.21",
        "hydra-core==1.3.2",
        "hydra-colorlog==1.2.0",
    ],
    extras_require={"search": ["hydra-optuna-sweeper==1.2.0"]},
    packages=find_packages(include=["src", "src.*", "configs"]),
    package_data={"configs": ["*.yaml", "*/*.yaml", "*/*/*.yaml"]},
    entry_points={
        "console_scripts": [
            "train_command=src.train:main",
            "eval_command=src.eval:main",
        ]
    },
)
