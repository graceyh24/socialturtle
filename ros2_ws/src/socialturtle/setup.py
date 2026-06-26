from setuptools import find_packages, setup

package_name = "socialturtle"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="tianpeng",
    maintainer_email="53916793+Tianpeng-Zhang@users.noreply.github.com",
    description="TODO: Package description",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "collision_avoid = socialturtle.collision_avoid:main",
            "human_detect = socialturtle.human_detect:main",
        ],
    },
)
