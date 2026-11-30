"""Flag visually similar images from different splits for human review."""
from PIL import Image, ImageOps


def difference_hash(path):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = gray.tobytes()
    fingerprint = 0
    for y in range(8):
        for x in range(8):
            i = 9 * y + x
            fingerprint = (fingerprint << 1) | (values[i] > values[i + 1])
    return fingerprint


def candidates(split_paths, distance=4):
    prior = []
    for split, paths in split_paths.items():
        current = []
        for path in paths:
            fingerprint = difference_hash(path)
            for other_split, other, other_hash in prior:
                bits = (fingerprint ^ other_hash).bit_count()
                if bits <= distance:
                    yield split, path.name, other_split, other.name, bits
            current.append((split, path, fingerprint))
        prior.extend(current)
