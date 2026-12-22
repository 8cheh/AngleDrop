"""Open the video without sending uncompressed Windows DIB frames to a codec.

A few instruments write 'cvid' in strh even though strf says BI_RGB and
the movi chunks are uncompressed BGR. Reading such frames through some
OpenCV backends can terminate the process before a Python exception is raised.
Inspect the actual bitmap format first. All offsets are discovered from RIFF.
"""
import struct
import cv2
import numpy as np


def _chunks(f, start, stop):
    pos = start
    while pos + 8 <= stop:
        f.seek(pos)
        tag, size = struct.unpack('<4sI', f.read(8))
        body = pos + 8
        end = body + size
        if end > stop:
            raise ValueError('AVI 数据块不完整，请从设备重新复制原文件。')
        if tag == b'LIST' and size >= 4:
            yield f.read(4), body + 4, end
        else:
            yield tag, body, end
        pos = end + (size & 1)


def _raw_stream(f, start, end):
    index = -1
    for key, s, e in _chunks(f, start, end):
        if key != b'strl':
            continue
        index += 1
        src = {}
        for tag, a, b in _chunks(f, s, e):
            if tag in (b'strh', b'strf'):
                f.seek(a)
                src[tag] = f.read(min(64, b-a))
                if tag == b'strf':
                    bounds = (a,b)
        stream = src.get(b'strh', b'')
        if stream[:4] != b'vids':
            continue
        info = src.get(b'strf', b'')
        if len(info) < 40 or len(stream) < 36:
            return None
        length, w, h, planes, bits, compression = struct.unpack_from('<IiiHHI', info)
        if length < 40 or compression != 0 or planes != 1:
            return None
        if bits not in (24, 32, 8):
            raise ValueError(f'不支持 {bits} 位未压缩 AVI，请导出为 24 位 RGB 视频。')
        if not (1 <= w <= 8192 and 1 <= abs(h) <= 8192):
            raise ValueError('AVI 分辨率无效或超出 8192 像素。')
        scale, rate, _, count = struct.unpack_from('<IIII', stream, 20)
        fps = rate / scale if scale else 0.
        palette = None
        if bits == 8:
            used = struct.unpack_from('<I', info, 32)[0] or 256
            start_fmt, end_fmt = bounds
            if used > 256 or start_fmt + length + 4 * used > end_fmt:
                raise ValueError('8 位 AVI 缺少完整调色板。')
            f.seek(start_fmt + length)
            palette = np.frombuffer(f.read(4 * used), np.uint8).reshape(-1,4)[:,:3]
        return index, w, h, fps, bits // 8, count, palette
    return None


class RawAvi:
    """Small read-only VideoCapture interface shared by preview and analysis."""
    backend = 'AVI-DIB'

    def __init__(self, path, spec, movies):
        number, self.w, height, self.fps, self.channels, declared, self.palette = spec
        self.h = abs(height)
        self.bottom_up = height > 0
        self.stride = (self.w*self.channels + 3) & ~3
        self.size = self.stride*self.h
        self.index = []
        self.pos = 0
        self.f = path.open('rb')
        stream = f'{number:02d}'.encode('ascii')
        tags = (stream + b'db', stream + b'dc')

        def scan(start, end, nested=False):
            for tag, a, b in _chunks(self.f, start, end):
                if tag == b'rec ' and not nested:
                    scan(a,b,True)
                elif tag in tags:
                    if b-a != self.size:
                        raise ValueError('AVI 帧与位图尺寸不符，请检查原文件是否完整。')
                    self.index.append(a)
                    if len(self.index)>50000:
                        raise ValueError('视频帧数超过 50,000 帧。')

        try:
            for start, end in movies:
                scan(start, end)
            if not self.index or (declared and declared != len(self.index)):
                raise ValueError('AVI 视频帧数与文件头不符，请检查文件是否完整。')
        except Exception:
            self.release()
            raise

    def isOpened(self):
        return not self.f.closed

    def release(self):
        self.f.close()

    def get(self, prop):
        return {1:self.pos, 3:self.w, 4:self.h, 5:self.fps, 7:len(self.index)}.get(prop,0)

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES or not 0 <= value < len(self.index):
            return False
        self.pos = int(value)
        return True

    def grab(self):
        if self.pos >= len(self.index):
            return False
        self.pos += 1
        return True

    def read(self):
        if self.pos >= len(self.index):
            return False, None
        self.f.seek(self.index[self.pos])
        buf = self.f.read(self.size)
        if len(buf) != self.size:
            return False, None
        self.pos += 1
        rows = np.frombuffer(buf,np.uint8).reshape(self.h,self.stride)
        if self.bottom_up:
            rows = rows[::-1]
        pixels = rows[:,:self.w*self.channels].reshape(self.h,self.w,self.channels)
        if self.palette is not None:
            if pixels.max() >= len(self.palette):
                raise ValueError('AVI 像素值超出调色板范围。')
            pixels = self.palette[pixels[:,:,0]]
        return True,np.ascontiguousarray(pixels[:,:,:3])


def open_video(path):
    """Choose by file contents, independent of the uploaded filename."""
    with path.open('rb') as f:
        header = f.read(12)
        if header[:4]==b'RIFF' and header[8:12]==b'AVI ':
            stop = 8+struct.unpack_from('<I',header,4)[0]
            if stop>path.stat().st_size or stop<12:
                raise ValueError('AVI 文件长度异常，请检查文件是否完整。')
            spec = None
            movies = []
            for kind,a,b in _chunks(f,12,stop):
                if kind == b'hdrl':
                    spec = _raw_stream(f,a,b)
                elif kind == b'movi':
                    movies.append((a,b))
            if spec:
                return RawAvi(path,spec,movies)
    return cv2.VideoCapture(str(path))
