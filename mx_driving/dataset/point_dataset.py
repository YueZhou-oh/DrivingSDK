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


from typing import List

from ..dataset.utils.dynamic_dataset import CapacityBucketingDynamicDataset


class PointCloudDynamicDataset(CapacityBucketingDynamicDataset):
    """Sorting mixin for a concrete dataset that supplies its sample metadata."""

    infos: List[dict]

    # This concrete hook sorts model metadata without extra call-time options.
    def sorting(self):  # pylint: disable=arguments-differ
        self.infos.sort(key=lambda x: x['voxel_num'], reverse=True)
        self.sorted_ids = list(range(len(self.infos)))
