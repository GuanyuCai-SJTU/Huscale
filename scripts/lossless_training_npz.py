"""Standard NumPy NPZ: LZMA for RGB, Deflate for numerical trajectories."""
from pathlib import Path
import zipfile
import numpy as np


def save_training_npz(file, arrays, *, rgb_compression='lzma'):
    methods={'lzma':zipfile.ZIP_LZMA,'deflate':zipfile.ZIP_DEFLATED}
    if rgb_compression not in methods:raise ValueError(rgb_compression)
    with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for key,value in arrays.items():
            if not key or '/' in key or '\\' in key:raise ValueError('Invalid NPZ array name')
            info=zipfile.ZipInfo(key+'.npy');info.compress_type=methods[rgb_compression] if key=='image_ego_view' else zipfile.ZIP_DEFLATED
            with archive.open(info,'w',force_zip64=True) as member:
                np.lib.format.write_array(member,np.asarray(value),allow_pickle=False)
