"""Read-only discovery. Names locate candidates; names never certify physical truth."""
from collections import Counter
import hashlib
from pathlib import Path
import struct
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from emg_cohort import FloatC3D
from motion_time_structure import locate_mouse
from reproduction_io import sha, snapshot


def ebml_metadata(path):
    """Read container Info/Tracks, skipping media clusters. No decoded image claims."""
    values = {}; visits = [0]
    def vint(f, retain=False):
        first = f.read(1)
        if not first: return None
        byte = first[0]; n = next((i for i in range(1, 9) if byte & (1 << (8-i))), None)
        if n is None: raise ValueError('EBML_VINT')
        raw = first+f.read(n-1)
        if len(raw) != n: raise ValueError('EBML_TRUNCATED')
        value = int.from_bytes(raw, 'big')
        return value if retain else value & ((1 << (7*n))-1)
    with Path(path).open('rb') as f:
        size = Path(path).stat().st_size
        def walk(end, depth=0):
            while f.tell() < end and depth < 8:
                visits[0] += 1
                if visits[0] > 10000: break
                key = vint(f, True)
                if key is None: break
                length = vint(f);start = f.tell();stop = min(start+length, end)
                if key in (0x18538067, 0x1549A966, 0x1654AE6B, 0xAE, 0xE0):
                    walk(stop, depth+1)
                elif key in (0x2AD7B1, 0x23E383, 0xB0, 0xBA, 0x83) and length <= 8:
                    values.setdefault(hex(key), []).append(int.from_bytes(f.read(length), 'big'))
                elif key == 0x4489 and length in (4, 8):
                    values['duration_ticks'] = struct.unpack('>f' if length == 4 else '>d', f.read(length))[0]
                elif key == 0x86 and length < 200:
                    values.setdefault('codecs', []).append(f.read(length).decode('utf-8', 'replace'))
                f.seek(stop)
                # All relevant header data precede media; stop at first media cluster.
                if key == 0x1F43B675: break
        walk(size)
    scale = values.get('0x2ad7b1', [1000000])[0]
    durations = values.get('0x23e383', [])
    return dict(width=values.get('0xb0'), height=values.get('0xba'),
        nominal_rates_hz=[1e9/d for d in durations if d > 0],
        duration_s=values.get('duration_ticks', 0)*scale/1e9 if 'duration_ticks' in values else None,
        container_fields=values, decoded_frames_inspected=False,
        timing_status='NOMINAL_CONTAINER_METADATA_NOT_VALIDATED_SYNC_OR_FRAME_TIMING')


def office_text(path):
    """Extract native XML/text without office drivers, macros or cached formulas."""
    suffix = path.suffix.lower()
    if suffix in ('.docx', '.pptx'):
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist() if
                n == 'word/document.xml' or n.startswith('word/header') or n.startswith('word/footer')
                or n.startswith('ppt/slides/slide') and n.endswith('.xml')
                or n.startswith('ppt/notesSlides/notesSlide') and n.endswith('.xml'))
            return dict(status='XML_TEXT_EXTRACTED_NO_IMAGE_OCR', sections=[
                dict(locator=n, text=' '.join(e.text or '' for e in ET.fromstring(z.read(n)).iter() if e.tag.split('}')[-1] == 't')) for n in names])
    if suffix == '.xlsx':
        from openpyxl import load_workbook
        w = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        try:
            sections = []
            for sheet in w:
                rows = []
                for row in sheet.iter_rows():
                    cells = [f'{c.coordinate}={c.value}' for c in row if c.value is not None]
                    if cells: rows.append(' | '.join(cells))
                sections.append(dict(locator=sheet.title, text='\n'.join(rows)))
            return dict(status='CELLS_EXTRACTED_NO_FORMULA_EXECUTION', sections=sections)
        finally:w.close()
    if suffix == '.pdf':
        return dict(status='NOT_PARSED_NO_EXISTING_LOCAL_PDF_PARSER', sections=[],
                    limitation='No installation allowed. PDF images/text not asserted absent.')
    return dict(status='UNSUPPORTED_NO_CONTENT_CLAIM', sections=[])


def inventory(root, progress=lambda _: None):
    root = Path(root)
    motion = sorted((root/'1.Motion').rglob('*'))
    videos = sorted((root/'2.Video').rglob('*'))
    docs = sorted((root/'0.Document').rglob('*'))
    rootdocs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in ('.docx', '.pptx', '.pdf', '.mp4')]
    c3ds = [p for p in motion if p.is_file() and p.suffix.lower() == '.c3d']
    camera = [p for p in motion if p.is_file() and p.suffix.lower() in ('.cal', '.xcp', '.system', '.xml', '.enf')]
    media = [p for p in videos+rootdocs if p.is_file() and p.suffix.lower() in ('.mkv', '.mp4')]
    operations = [p for p in docs+rootdocs if p.is_file() and p.suffix.lower() in ('.docx', '.xlsx', '.pptx', '.pdf')]
    used = {};rows = [];calibration = [];document = [];video = []
    for i, p in enumerate(c3ds):
        relative = p.relative_to(root).as_posix();used[relative] = snapshot(p)
        system = 'Vicon' if '1.Vicon' in p.parts else 'Cortex'
        row = dict(path=relative, sha256=used[relative]['sha256'], system=system,
            filename_candidate_only=any(s in p.stem.lower() for s in ('static', 'tpose', 'calib', 'wand')),
            stationary_confirmed=False, known_speed_confirmed=False, same_recording_reference='UNCONFIRMED',
            sync='UNVERIFIED', physical_reference_status='NOT_ESTABLISHED',
            reason='NO_VERIFIED_INDEPENDENT_MOTION_OR_SYNC_RECORD')
        c = None
        try:
            c = FloatC3D(p)
            labels = sum((c.p.get('POINT:LABELS'+s, []) for s in ('', '2', '3')), [])
            row.update(fs=float(c.fm), frames=int(c.frames), first_frame=int(c.first),
                source_unit=c.p.get('POINT:UNITS'), point_labels=labels,
                analog_labels=c.labels, processing_metadata={k:v for k,v in c.p.items()
                    if k.startswith(('MANUFACTURER:', 'PROCESSING:', 'EVENT:', 'FORCE_PLATFORM:'))})
            try:row['mouse_marker_indices'] = locate_mouse(labels, system);row['three_mouse_markers_present'] = True
            except ValueError as exc:row.update(three_mouse_markers_present=False, marker_reason=str(exc))
            row['metadata_status'] = 'READ_NATIVE_METADATA_ONLY'
        except Exception as exc:
            row.update(metadata_status='UNRESOLVED', metadata_reason=type(exc).__name__+':'+str(exc))
        finally:
            if c is not None:c.close()
        rows.append(row)
        if i % 100 == 0:progress('C3D_HEADERS_AND_HASHES_'+str(i))
    for p in camera:
        name = p.relative_to(root).as_posix();used[name] = snapshot(p)
        raw = p.read_bytes()
        try:
            xml = ET.fromstring(raw)
            counts = Counter(e.tag.split('}')[-1] for e in xml.iter())
            text_status = 'XML_METADATA'; snippet = dict(element_counts=dict(counts), root_tag=xml.tag, root_attributes=xml.attrib)
        except ET.ParseError:
            text_status = 'TEXT_OR_BINARY_NO_CALIBRATION_INTERPRETATION';snippet = dict(prefix_hex=raw[:64].hex())
        calibration.append(dict(path=name, sha256=used[name]['sha256'], content_status=text_status,
            metadata=snippet, applicability='CONFIGURATION_CLUE_ONLY_NOT_PHYSICAL_SPEED_TRUTH',
            compatible_with_historical='NOT_INDEPENDENTLY_ESTABLISHED'))
    for p in operations:
        name = p.relative_to(root).as_posix();used[name] = snapshot(p)
        try:extracted = office_text(p)
        except Exception as exc:extracted = dict(status='EXTRACTION_ERROR', reason=type(exc).__name__+':'+str(exc), sections=[])
        document.append(dict(path=name, sha256=used[name]['sha256'], **extracted,
            reference_status='REQUIRES_CONTENT_REVIEW_NOT_AUTOMATIC_TRUTH'))
    for i, p in enumerate(media):
        name = p.relative_to(root).as_posix();used[name] = snapshot(p)
        try:meta = ebml_metadata(p) if p.suffix.lower() == '.mkv' else dict(status='MP4_NOT_PARSED_NO_DECODER')
        except Exception as exc:meta = dict(status='METADATA_ERROR', reason=type(exc).__name__+':'+str(exc))
        video.append(dict(path=name, sha256=used[name]['sha256'], **meta,
            c3d_identity='UNCONFIRMED', spatial_scale='UNVERIFIED', synchronization='UNVERIFIED',
            annotation_precision='UNVERIFIED', suitability='NOT_USABLE_AS_QUANTITATIVE_TRUTH_YET'))
        if i % 50 == 0:progress('VIDEO_METADATA_AND_HASHES_'+str(i))
    images = []
    for p in sorted(list((root/'photo').rglob('*'))+[x for x in videos if x.suffix.lower() == '.png']):
        if not p.is_file() or p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            continue
        name = p.relative_to(root).as_posix();used[name] = snapshot(p)
        try:
            from PIL import Image
            with Image.open(p) as im:
                exif = im.getexif()
                meta = dict(width=im.width, height=im.height,
                    camera_model=str(exif.get(272, '')), datetime=str(exif.get(306, '')))
        except Exception as exc:meta = dict(error=type(exc).__name__+':'+str(exc))
        images.append(dict(path=name, sha256=used[name]['sha256'], **meta,
            c3d_identity='UNCONFIRMED', physical_scale='UNVERIFIED',
            suitability='VISUAL_CONFIGURATION_CLUE_ONLY_NO_TIME_MAPPING'))
    all_files = [p for p in motion+videos+docs+rootdocs if p.is_file()]
    return dict(c3d=rows, calibration=calibration, documents=document, video=video, images=images,
        consumed_sources=used, file_counts=dict(Counter(p.suffix.lower() for p in all_files)),
        confirmed_usable_references=[], status='REFERENCE_INSUFFICIENT',
        scope_limitations=['No decoded video frames or PDF/image OCR; none assumed absent.',
            'No independent trial mapping, calibration accuracy certificate or validated time mapping supplied.',
            'Files outside 1.Motion, 2.Video, 0.Document and root office/media are not a physical-reference search corpus.',
            'No participant speed signal used to select stationary intervals.'])
