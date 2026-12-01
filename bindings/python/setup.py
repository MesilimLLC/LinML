"""Wheel tagging hook.

Pure builds (sdist, default wheel) stay platform-independent. The release
workflow sets LINML_PLAT_NAME (e.g. manylinux_2_28_x86_64) after staging the
native library into linml/_native/ so the wheel is tagged for the platform
it ships binaries for.
"""

import os

from setuptools import setup

options = {}
plat = os.environ.get("LINML_PLAT_NAME")
if plat:
    options["bdist_wheel"] = {"plat_name": plat}

setup(options=options)
