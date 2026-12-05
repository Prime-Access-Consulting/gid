import io
import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, PngImagePlugin

import gid

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
OLD_XMP = (
    '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
    'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" photoshop:City="Raleigh">'
    '<dc:title><rdf:Alt><rdf:li xml:lang="x-default">Kept title</rdf:li></rdf:Alt></dc:title></rdf:Description>'
    '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
    '<Iptc4xmpExt:ArtworkContentDescription>Old text</Iptc4xmpExt:ArtworkContentDescription></rdf:Description>'
    '</rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
)
DESCRIPTION = 'A sign reads "Cafe & Bar" <open> in white letters.'


def read_xmp(path):
    with Image.open(path) as image:
        xmp = image.info.get("xmp") or image.info.get("XML:com.adobe.xmp")
    return xmp.decode("utf-8") if isinstance(xmp, bytes) else xmp


def description_values(xmp):
    """Return every ArtworkContentDescription value, as ('attr' | 'elem', text)."""
    root = ET.fromstring(re.sub(r"<\?xpacket.*?\?>", "", xmp, flags=re.DOTALL).strip())
    values = []
    for element in root.iter(RDF + "Description"):
        if gid.DescriptionMetadata.PROPERTY in element.attrib:
            values.append(("attr", element.attrib[gid.DescriptionMetadata.PROPERTY]))
        values.extend(("elem", child.text) for child in element.findall(gid.DescriptionMetadata.PROPERTY))
    return values


def pixels(path, frame=0):
    with Image.open(path) as image:
        image.seek(frame)
        return image.convert("RGBA").tobytes()


class DescribedCopyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def copy(self, source, name):
        target = self.root / name
        gid.FileHelper.write_described_copy(str(source), str(target), DESCRIPTION)
        return target

    def jpeg(self, name="photo.jpg", xmp=None):
        path = self.root / name
        exif = Image.Exif()
        exif[0x010F] = "Test camera"
        Image.new("RGB", (64, 48), (10, 120, 200)).save(path, quality=90, exif=exif.tobytes())
        if xmp:
            data = path.read_bytes()
            payload = gid.DescriptionMetadata.JPEG_XMP_HEADER + xmp.encode("utf-8")
            path.write_bytes(data[:2] + b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload + data[2:])
        return path

    def test_jpeg_copy_gets_description_attribute_without_reencoding(self):
        source = self.jpeg()
        copy = self.copy(source, "copy.jpg")
        xmp = read_xmp(copy)
        self.assertEqual(description_values(xmp), [("attr", DESCRIPTION)])
        self.assertIn('xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"', xmp)
        self.assertEqual(pixels(source), pixels(copy))
        with Image.open(copy) as image:
            self.assertEqual(image.getexif()[0x010F], "Test camera")
        self.assertEqual(int(os.path.getmtime(source)), int(os.path.getmtime(copy)))

    def test_existing_xmp_is_kept_and_old_description_replaced(self):
        copy = self.copy(self.jpeg(xmp=OLD_XMP), "copy.jpg")
        xmp = read_xmp(copy)
        self.assertEqual(description_values(xmp), [("attr", DESCRIPTION)])
        self.assertIn("Kept title", xmp)
        self.assertIn('photoshop:City="Raleigh"', xmp)
        self.assertEqual(copy.read_bytes().count(gid.DescriptionMetadata.JPEG_XMP_HEADER), 1)

    def test_multi_picture_jpeg_keeps_its_second_image(self):
        source = self.root / "multi.jpg"
        Image.new("RGB", (80, 60), "red").save(
            source, "MPO", save_all=True, append_images=[Image.new("RGB", (40, 30), "green")]
        )
        copy = self.copy(source, "copy.jpg")
        self.assertEqual(description_values(read_xmp(copy)), [("attr", DESCRIPTION)])
        with Image.open(copy) as image:
            self.assertEqual(image.n_frames, 2)
            first_size = image.mpinfo[0xB002][0]["Size"]
        self.assertEqual(copy.read_bytes()[first_size - 2:first_size], b"\xff\xd9")
        self.assertEqual(pixels(source, 1), pixels(copy, 1))

    def test_png_compressed_xmp_is_merged(self):
        source = self.root / "graphic.png"
        info = PngImagePlugin.PngInfo()
        info.add_itxt("XML:com.adobe.xmp", OLD_XMP, zip=True)
        Image.new("RGBA", (30, 20), (1, 2, 3, 128)).save(source, pnginfo=info)
        copy = self.copy(source, "copy.png")
        xmp = read_xmp(copy)
        self.assertEqual(description_values(xmp), [("attr", DESCRIPTION)])
        self.assertIn("Kept title", xmp)
        self.assertEqual(pixels(source), pixels(copy))

    def test_other_formats_and_damaged_files_are_copied_byte_for_byte(self):
        source = self.root / "scan.tiff"
        Image.new("RGB", (8, 8)).save(source)
        damaged = self.root / "damaged.jpg"
        damaged.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x00")
        with self.assertLogs("gid", "INFO"):
            self.assertEqual(self.copy(source, "copy.tiff").read_bytes(), source.read_bytes())
            self.assertEqual(self.copy(damaged, "copy damaged.jpg").read_bytes(), damaged.read_bytes())

    def test_copy_never_replaces_an_existing_file(self):
        source = self.jpeg()
        (self.root / "taken.jpg").write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.copy(source, "taken.jpg")
        self.assertEqual((self.root / "taken.jpg").read_bytes(), b"keep")

    @unittest.skipIf(gid.pillow_heif is None, "pillow-heif is not installed")
    def test_turned_heic_is_described_and_copied_as_upright_jpeg(self):
        upright = Image.new("RGB", (60, 90), "white")
        upright.paste((255, 0, 0), (0, 0, 60, 15))
        exif = Image.Exif()
        exif[0x0112] = 6  # Stored a quarter turn off; pillow-heif writes it as an irot box.
        source = self.root / "IMG_0001.HEIC"
        upright.transpose(Image.Transpose.ROTATE_90).save(source, "HEIF", exif=exif.tobytes(), quality=95)

        prepared = gid.FileHelper.prepare_image(str(source), 16)
        self.assertEqual((prepared.mime_type, prepared.frame_orientation()), ("image/jpeg", "portrait"))
        self.assertEqual(gid.FileHelper.copy_extension(str(source)), ".jpg")

        copy = self.copy(source, "copy.jpg")
        self.assertEqual(description_values(read_xmp(copy)), [("attr", DESCRIPTION)])
        with Image.open(copy) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (60, 90)))
            self.assertEqual(image.getexif().get(0x0112, 1), 1)
            red, green, blue = image.getpixel((30, 5))
            self.assertGreater(red, 200)
            self.assertLess(green, 60)


if __name__ == "__main__":
    unittest.main()
