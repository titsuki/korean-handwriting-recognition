"""Bounded image decoding and one versioned preprocessing pipeline."""
import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from .hangul import InputError

IMAGE_LIMITS = {'formats':['PNG','JPEG'],'max_file_bytes':5242880,'max_request_bytes':6291456,
                'max_width':2048,'max_height':2048,'max_pixels':4194304,'single_frame':True}
PREPROCESSING = {'version':'gray64-v1','exif_transpose':True,'alpha_background':255,
                 'mode':'L','size':[64,64],'interpolation':'BILINEAR','mean':[0.5],
                 'std':[0.5],'limits':IMAGE_LIMITS}


def decode_image(raw):
    if len(raw)>IMAGE_LIMITS['max_file_bytes']:
        raise InputError('input_too_large','画像ファイルの容量上限を超えています。','file',413)
    if not raw:
        raise InputError('invalid_image','画像を読み込めません。','file',400)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in IMAGE_LIMITS['formats'] or getattr(image,'n_frames',1)!=1:
                    raise InputError('unsupported_image_format','単一フレームのPNGまたはJPEGを指定してください。','file',415)
                w,h=image.size
                if not (1<=w<=2048 and 1<=h<=2048) or w*h>4194304:
                    raise InputError('input_too_large','画像の寸法・画素数の上限を超えています。','file',413)
                image.load()
                result=ImageOps.exif_transpose(image).copy()
                return result
    except InputError:
        raise
    except (Image.DecompressionBombWarning,Image.DecompressionBombError) as error:
        raise InputError('input_too_large','画像の展開量が上限を超えています。','file',413) from error
    except (UnidentifiedImageError,OSError,ValueError,SyntaxError) as error:
        raise InputError('invalid_image','画像を完全に読み込めません。','file',400) from error


def resize_image(image):
    image=ImageOps.exif_transpose(image)
    if image.mode in ('RGBA','LA') or (image.mode=='P' and 'transparency' in image.info):
        rgba=image.convert('RGBA')
        background=Image.new('RGBA',rgba.size,(255,255,255,255))
        image=Image.alpha_composite(background,rgba)
    return np.asarray(image.convert('L').resize((64,64),Image.Resampling.BILINEAR),dtype=np.uint8).copy()


def preprocess_image(image):
    if isinstance(image,(bytes,bytearray)):
        image=decode_image(image)
    return torch.from_numpy(resize_image(image)).unsqueeze(0).float().div_(127.5).sub_(1)
