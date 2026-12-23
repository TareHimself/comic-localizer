import numpy as np
from numpy.typing import NDArray
from typing import TypeAlias

# Vector3: TypeAlias = NDArray[np.float32]  # dtype only
Vector2: TypeAlias = NDArray[np.float32]
Vector2i: TypeAlias = NDArray[np.int32]
Vector3u8: TypeAlias = NDArray[np.uint8]
Vector4i: TypeAlias = NDArray[np.int32]

# One (x, y) row per point, in whole pixels. The points belong to the shape.
Polygon: TypeAlias = NDArray[np.int32]
