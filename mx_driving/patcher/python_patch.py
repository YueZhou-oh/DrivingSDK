# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
python patches for NPU adaptation.

Provides NPU-compatible replacements for python operators including:
- CollectionsCompat
"""

from mx_driving.patcher.patch import (
    LegacyPatch,
    Patch,
)


class CollectionsCompat(Patch):
    """Iterable patch for collections."""

    name = "Iterable"
    legacy_name = "Iterable"
    target_module = "python"
    apply_before_collect = True

    @staticmethod
    def _patch_deprecated_aliases(collections, _options):
        changed = False

        if not hasattr(collections, "Iterable"):
            # In python3.11, the Iterable move to collections.abc, which may cause import error
            collections.Iterable = collections.abc.Iterable
            changed = True

        # If nothing changed, surface as SKIPPED via LegacyPatch semantics.
        if not changed:
            raise AttributeError(
                "deprecated aliases already exist in this python runtime; CollectionsCompat is not needed"
            )

    @classmethod
    def patches(cls, options=None):
        return [
            LegacyPatch(cls._patch_deprecated_aliases, target_module="collections", options=options),
        ]
