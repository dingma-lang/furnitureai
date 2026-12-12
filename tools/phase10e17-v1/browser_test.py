"""Exercise the real Chrome renderer using CDP and an isolated synthetic store."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading

from PIL import Image
from projects import FRAME, HERE, TAXONOMY, digest, load_projects
from serve import server


def synthetic(directory):
    path = directory / 'fixture.png'
    Image.new('RGB', (400, 240), 'steelblue').save(path)
    photo = dict(width=400, height=240, bytes=path.stat().st_size, image_sha256=digest(path),
                 box_frame=FRAME, original_filename=path.name)
    obj = dict(id='fixture-native-1', box=[200, 100, 300, 180], native_label='fixture-chair',
               suggested_category='chair', native_annotation={'instance': 'test-only', 'box': [200, 100, 300, 180]})
    native = dict(schema='modern-room-source-annotations-v1', **{k:photo[k] for k in ('width','height','image_sha256','box_frame')},
                  source_id='synthetic-test', annotation_license='synthetic fixture',
                  source_file_sha256=hashlib.sha256(str(obj).encode()).hexdigest(), annotations=[obj])
    return dict(file=path, photo=photo, title='Synthetic UI test only', source_id='synthetic-fixture',
                source_group='synthetic', purpose='synthetic-test', taxonomy=TAXONOMY,
                evidence_sha256='0'*64, source_annotations=native,
                rights=dict(source_page='synthetic', creator_credit='test fixture', license='synthetic', license_url='fixture'),
                observations=dict(clear_categories=[], possible_categories=[], observed='', annotation_requirements='', privacy=''))


def run():
    projects = load_projects()
    # Existing Windows VS Code provides a Node runtime with WebSocket; no packages installed.
    base = Path('/mnt/c/Users')
    runtimes = sorted(base.glob('*/AppData/Local/Programs/Microsoft VS Code/Code.exe'))
    if not runtimes:
        raise RuntimeError('Existing Windows VS Code Node runtime unavailable')
    driver = (HERE / 'browser_test.cjs').read_bytes()
    with tempfile.TemporaryDirectory() as folder:
        directory = Path(folder)
        projects['fixture'] = synthetic(directory)
        with server(0, projects, directory / 'drafts') as http:
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                subprocess.run([str(runtimes[0]), '-', str(http.server_port)], input=driver,
                               env=dict(os.environ, ELECTRON_RUN_AS_NODE='1', WSLENV='ELECTRON_RUN_AS_NODE'),
                               check=True, timeout=120)
            finally:
                http.shutdown()
                thread.join()
        written = list((directory / 'drafts').rglob('draft-*.json'))
        if len(written) != 2 or any(p.parent.name != 'fixture' for p in written):
            raise ValueError('Expected only two isolated synthetic draft revisions')


if __name__ == '__main__':
    run()
