import os
from glob import glob
from setuptools import setup

package_name = "socialturtle"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "models"), glob("models/*.tflite")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="you",
    maintainer_email="you@example.com",
    description="Human detection, tracking, and obstacle-aware following",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "perception_node = socialturtle.perception_node:main",
            "obstacle_monitor_node = socialturtle.obstacle_monitor_node:main",
            "follower_controller_node = socialturtle.follower_controller_node:main",
        ],
    },
)
