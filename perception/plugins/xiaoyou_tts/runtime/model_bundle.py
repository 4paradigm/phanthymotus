"""Pinned Xiaoyou model contract, verification and installation.

Production downloads probe pinned COS and ModelScope sources via the shared
verified-bundle downloader. An internal HTTP mirror is available only through
the explicitly named test opt-in. Existing bundles are rehashed before use;
unknown/corrupt destinations are preserved.
"""
from contextlib import contextmanager, suppress
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
from urllib.parse import quote, urlencode, urlsplit
from zipfile import ZipFile

SOURCE_SHA = '5cb121fcbf9b6584fd57037f2c2d4aa77279d190bdfdc04c6ae471665ba1936c'

FRONTEND_FILE = 'frontend/phonemizer.py'
FRONTEND_SHA = 'e11045eeda1ed090dfa907f454a941ac2a1305454f5ffa2e169389ae890ac8ea'
_RELEASE_FRONTEND_SHA = '650f908b1f9ef473656e537630b8c2823b7a3633ff8a562745cc5d7ce1db0dc5'

NORMALIZATION_REVISION = '01yuewen-contextual-polyphones-compact-20261118'

NORMALIZATION_MODULE_SHAS = {
    'frontend/numbers.py': '7bd2edc9672b3057fd3a4ff17c1c5e8cb0fbf6d45dd4326d06fdac37fa1271a4',
}
# The immutable model manifest records the source from its original export.
# The installed frontend is verified against the current hashes above.
_RELEASE_NORMALIZATION_MODULE_SHAS = {
    'frontend/normalization.py': '839d57f1c99a2ccd04780f117fc377f523e5447cb901f772b1da6b8cbec39047',
    'frontend/numbers.py': 'b89d92f17e977f58e0889d6f77050724e5307b15a05d35b3b3c4bb2984a68d57',
    'frontend/pronunciation.py': '37f97358f67e9f7d57706640045a0a07b04e4399057953f46e5c2b4a8351ba23',
    'frontend/segmentation.py': 'd94d38877734783911b10063215e0e8a80ece7729031c0dc2ac3b0e85dcfbd8d',
}

TERMS_FILE = 'frontend/terms.json'
TERMS_SHA = '702e57cf300e39417e5054d0a3f0f6400bd3e36b240feb08f82c823b83b5024a'

PHONE_ABI = 'kokoro-v1.0-misaki-0.9.4-xiaoyou-v6'

VOCAB_SHA = '248ee3192acfc27a9907180354a0efaa63389047a6ff78c3f75e2e19466d0b76'

CONFIG_SHA = '5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f'

GLOBAL_STEP = 8000

VOICE_ID = '01yuewen'

VOICEPACKS = {
    '01yuewen': '台湾腔（悦文）',
    '02zhushou': '知性从容',
    '03yuanqi': '明朗元气',
    '04nuantang': '温暖柔和',
    '05zhilan': '优雅知性',
    '06qingyan': '清晰干练',
}
DEFAULT_VOICEPACK = '01yuewen'
DEFAULT_VOICEPACK_LABEL = VOICEPACKS[DEFAULT_VOICEPACK]
VOICEPACK_IDS = tuple(VOICEPACKS)
VOICEPACK_LABELS = tuple(VOICEPACKS.values())
_VOICEPACK_BY_LABEL = {label: vid for vid, label in VOICEPACKS.items()}
_VOICEPACK_BY_INDEX = {idx: vid for idx, vid in enumerate(VOICEPACK_IDS)}

VOICEPACK_FILE_SHAS = {
    '01yuewen': 'a82c1c9920e4639270b32653ac8ea520e4b3ebbff9367a1988f8a612cb6e7751',
    '02zhushou': 'aa733602619c4920131c64fffdc56b1793cb12d8f29b538ca8219ccc064fbb0f',
    '03yuanqi': '34ec2533a06d1f2d51350ae41b1f8851924b2b3a8e90aa2b466285a320668529',
    '04nuantang': '4525c40b9c5c1596c690bf8b3f5bfb4a412b348b3a1a6944fca7d5a7e3920cf5',
    '05zhilan': '57a177d8d7403cb9be892b970b9a4d5ff4a158d8521755e96b76febcd79772f6',
    '06qingyan': '820e52d491afe297a24ec6be1a68a8ba7f4658961950ccdd2e3d93760c54ffec',
}

VOICEPACK_RAW_SHAS = {
    '01yuewen': 'e7f1cd034e257286f91400506ea66294a77969917d4b18702c677ef5161c21fd',
    '02zhushou': '1de5566def3bc44c82b7820bcf290ed812aa810165a1edccde6731f56a7f2df6',
    '03yuanqi': 'ffd8fef0fc484f5095959a05350538f1be4ceff2e62881af087c851358f45ea1',
    '04nuantang': 'c2f3cab52ab595e32a6cdb5f4199464e2b6c88a1b25fae944c3802b8a00da90e',
    '05zhilan': '75484144a1492a10d57b60ca6f18338e56422bcef5baf35f9ea9509d2e9a9506',
    '06qingyan': '6597a4474e7aaf774916216167c56f2abeb76fc23fa6476fdd75cead68f11771',
}


def resolve_voicepack(value=None):
    """Resolve a Chinese label, canonical voicepack ID, or 0..5 index."""
    if value is None or value == '':
        return DEFAULT_VOICEPACK
    if isinstance(value, bool):
        raise ValueError('Invalid voicepack value')
    if isinstance(value, int):
        if value in _VOICEPACK_BY_INDEX:
            return _VOICEPACK_BY_INDEX[value]
        raise ValueError(f'Unknown voicepack index: {value}')
    text = str(value).strip()
    if text in VOICEPACKS:
        return text
    if text in _VOICEPACK_BY_LABEL:
        return _VOICEPACK_BY_LABEL[text]
    if text.isdigit():
        idx = int(text)
        if idx in _VOICEPACK_BY_INDEX:
            return _VOICEPACK_BY_INDEX[idx]
    raise ValueError(f'Unknown Xiaoyou voicepack: {value!r}')


NATIVE_WEIGHTS_SHA = '25644c615dbd5107d4797e549c4600324938ed29370c04b6bd8e1522e4754cf7'

# The published archive records the pre-merge excitation source.
PHASE_DSP_SHA = '82e542dc0d002ff5214779ae568b66407cd0f2770495bb7614fc58bc3804a4b4'
SYNTHESIS_SOURCE_SHA = '6e77f332a8d24524c0c61cc0b4980179ab6de598fbc8068aef955bfbce7fa548'

STYLE_FILE_SHA = 'a82c1c9920e4639270b32653ac8ea520e4b3ebbff9367a1988f8a612cb6e7751'

STYLE_RAW_SHA = 'e7f1cd034e257286f91400506ea66294a77969917d4b18702c677ef5161c21fd'

GRAPH_SHAS = {'acoustic': 'c4d4d6def91403241a41250eec93ac3e754eea308249aee216eb7d0f8823266f',
 'encoder': '6bfa7925486b1f68c0a5643ffa807303e523a16962761100d4c23e670b13867a',
 'vocoder': '409de8d7fd66b09468733fb693cdeb95fabbdf22b33fae1a368d0b14511a1ef5'}

PLAN_SHAS = {'acoustic': 'e2d1b9b2fbfab383edd6105ace2969351410fabef59bb79a5fb063f2ba3280ae',
 'encoder': '0bd342fdd5d3ce18ed0f03bd0d1fffb18af0bda5f1b88500a13ebf0b32c8f095',
 'vocoder': 'e1a2cf9c008de94a08490bb76a95791ad8319ac4e35b8ffbc6cc7e8da25f5824'}

EXPECTED_PROFILES = {'acoustic': {'d': [[1, 640, 3], [1, 640, 128], [1, 640, 512]],
              'indices': [[3], [512], [832]],
              'style': [[1, 256], [1, 256], [1, 256]],
              't_en': [[1, 512, 3], [1, 512, 128], [1, 512, 512]]},
 'encoder': {'speed': [[1], [1], [1]],
             'style': [[1, 256], [1, 256], [1, 256]],
             'tokens': [[1, 3], [1, 128], [1, 512]]},
 'vocoder': {'excitation_noise': [[1, 1800, 9], [1, 153600, 9], [1, 438000, 9]],
             'f0': [[1, 6], [1, 512], [1, 1460]],
             'features': [[1, 512, 6], [1, 512, 512], [1, 512, 1460]],
             'source_phase': [[1, 1800, 9], [1, 153600, 9], [1, 438000, 9]],
             'style': [[1, 256], [1, 256], [1, 256]]}}

JP5_GRAPH_SHAS = {'acoustic': 'da454f9b551a939d47d0a30e2a20fc485204e1d3864e25540f2205509517b565',
 'encoder': 'd7c6e0977cc583e0710f939e6cf2830b70e2751942d2f5074f6437bd56fbcd53',
 'vocoder': '6d04c8e256d40897ef8aa25fe52744f773781d9fe856c95c44c2e0cb6671ff44'}
JP5_PLAN_SHAS = {'acoustic': '2bb06484656f72e5120b4f059943d29fa4a22a91c2478b7475e9202eb5a26069',
 'encoder': 'a9ff684f9391c0a85713ec544ec3c6313a5dd244f019b41bcff1125bc0294549',
 'vocoder': '48cd11be2c6d1a6783b7d2fba8f558a5d60fab835109ec07faccb9cd6c20536a'}
JP5_EXPECTED_PROFILES = {'acoustic': {'d': [[1, 640, 3], [1, 640, 128], [1, 640, 512]],
              'indices': [[3], [512], [832]],
              'style': [[1, 256], [1, 256], [1, 256]],
              't_en': [[1, 512, 3], [1, 512, 128], [1, 512, 512]]},
 'encoder': {'speed': [[1], [1], [1]],
             'style': [[1, 256], [1, 256], [1, 256]],
             'tokens': [[1, 3], [1, 128], [1, 512]]},
 'vocoder': {'excitation_noise': [[1, 1800, 9], [1, 153600, 9], [1, 438000, 9]],
             'f0': [[1, 6], [1, 512], [1, 1460]],
             'features': [[1, 512, 6], [1, 512, 512], [1, 512, 1460]],
             'source_phase': [[1, 1800, 9], [1, 153600, 9], [1, 438000, 9]],
             'style': [[1, 256], [1, 256], [1, 256]]}}
TRT_VERSION_PREFIX = {5: '8.5.2', 6: '10.4'}

STREAM_POLICY = {'activation_allocation': {'default': 'fixed',
                           'release': 'after_confirmed_original_stream_sync',
                           'shape_mode': 'per_stage_lease_after_input_shape_validation',
                           'supported': ['fixed', 'shape']},
 'allow_frame_truncation': False,
 'allowed_first_output_policies': ['clause', 'sentence'],
 'default_first_output_policy': 'clause',
 'join_padding': {'kind': 'PCM16_exact_zero_only',
                  'max_leading_samples': 2000,
                  'max_trailing_samples': 2000,
                  'sample_rate': 16000,
                  'scope': 'selected_first_output_to_full_tail_only'},
 'max_T': 730,
 'mode': 'natural_text_streaming',
 'pcm_postprocessing': {'ambiguous_join_fallback': 'complete_reference',
                        'complete_reference_PCM_preserved': True,
                        'default_prefix_enabled': True,
                        'native_context_samples': 12023,
                        'prefix_samples': 8000,
                        'sample_rate': 16000},
 'preserve_full_text': True,
 'proactive_span_limit': 2,
 'speed': 1.0,
 'split_strategy': 'safe_first_punctuation_clause_then_full_tail_with_lossless_semantic_fallback',
 'supported_F_range': [6, 1460],
 'first_clause_selection': {'keep_complete_sentence_spoken_units_max': 24,
                            'minimum_prefix_spoken_units': 12,
                            'spoken_units': 'CJK ideographs plus twice ASCII word/number token '
                                            'count',
                            'punctuation': 'first safe comma, colon or enumeration boundary after two complete items inside the first complete sentence; retain original punctuation',
                            'short_or_ambiguous_fallback': 'complete_sentence'}}

OPERATING_F_RANGE = [6, 1460]



def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def unpack_jp6_english_model(model_dir, destination):
    """Make the pinned wheel importable without altering the verified model tree."""
    wheel = Path(model_dir) / 'frontend/en_core_web_sm-3.8.0-py3-none-any.whl'
    size = 12_806_118
    with wheel.open('rb') as stream:
        data = stream.read(size + 1)
    expected = '1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85'
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Xiaoyou JP6 English model wheel differs from the pinned resource')
    with ZipFile(BytesIO(data)) as archive:
        archive.extractall(destination)


def validate_frontend_files(front, directory):
    """Bind model metadata, the fixed Git contract and real package files."""
    if not isinstance(front, dict) or (
            front.get('abi') != PHONE_ABI
            or front.get('source_sha256') != _RELEASE_FRONTEND_SHA
            or front.get('terms_file') != TERMS_FILE
            or front.get('terms_sha256') != TERMS_SHA
            or front.get('vocab_sha256') != VOCAB_SHA
            or front.get('normalization_revision') != NORMALIZATION_REVISION
            or front.get('normalization_modules') != _RELEASE_NORMALIZATION_MODULE_SHAS):
        raise ValueError('Xiaoyou frontend metadata differs from the fixed source contract')
    root = Path(directory).resolve()
    files = {FRONTEND_FILE: FRONTEND_SHA, **NORMALIZATION_MODULE_SHAS}
    # Shared V4 helpers are provided by the application revision.
    for name, expected in files.items():
        path = root / name
        if (path.is_symlink() or not path.is_file()
                or root not in path.resolve().parents or sha(path) != expected):
            raise ValueError('Xiaoyou frontend source missing, linked or SHA-mismatched: ' + name)
    return dict(files)



MANIFEST = 'runtime_manifest.json'
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_BUNDLE_BYTES = 2 * 1024 * 1024 * 1024

_MODEL_RELEASE = {'asset_bytes': 318194319,
 'asset_sha256': 'acf3d4b400338be1281566d392c5c383a093a62018c3648103cbe70b396fb6bc',
 'modelscope_file': 'xiaoyou-multivoice-jp6-fp32-exp8k-20261204-v2.tar.gz',
 'modelscope_repo': 'lanxijiang/xiaoyou01',
 'modelscope_revision': '0241b8327ce790fef4f070a3f0deef58301a09db',
 'runtime_manifest_sha256': 'bbece2f2ffceb8fadd92b3fab02c87e63a5e577052c23f9992336eb0bda1f5ce'}

_JP5_MODEL_RELEASE = {'asset_bytes': 318772628,
 'asset_sha256': '72977a2cedda4b4e34f75a6272ce88d838965b1eee90009f292a193f1e83d06f',
 'modelscope_file': 'xiaoyou-multivoice-jp511-fp32-exp8k-20261204-v2.tar.gz',
 'modelscope_repo': 'lanxijiang/xiaoyou01',
 'modelscope_revision': '6b7ffa3755b98c4fc016ce64a001e407b0425718',
 'runtime_manifest_sha256': 'ac303abf52f6873ee1928f877d6a2e4661f0a474fff081161e80019ec6819656'}


def detect_jetpack_major():
    image_major = {'511': 5, '61': 6}.get(os.environ.get('XIAOYOU_TTS_IMAGE_JP'))
    try:
        release = Path('/etc/nv_tegra_release').read_text()
    except FileNotFoundError:
        return image_major
    except OSError:
        return None
    match = re.match(r'^#\s*R(35|36)\b', release)
    release_major = {'35': 5, '36': 6}[match[1]] if match else None
    if release_major is not None and image_major is not None and release_major != image_major:
        raise RuntimeError('Xiaoyou JetPack image and L4T release differ')
    return release_major


def _model_release(jetpack_major):
    major = jetpack_major if jetpack_major is not None else detect_jetpack_major()
    return _JP5_MODEL_RELEASE if major == 5 else _MODEL_RELEASE


def _digest(value, name):
    value = str(value or '').lower()
    if not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('A fixed SHA256 is required for ' + name)
    return value


def _relative(name):
    from utils.model_downloader import _check_bundle_relpath

    if not isinstance(name, str):
        raise ValueError('Invalid bundle relative path')
    _check_bundle_relpath(name)
    if name.count('/') >= 8 or len(name) > 512:
        raise ValueError('Bundle relative path is too long')
    return name


def _verified_bundle(root, expected_manifest_sha256):
    from utils.model_downloader import _verify_pinned_file

    root = Path(root)
    manifest_path = root / MANIFEST
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError('Missing V6 runtime_manifest.json')
    if sha(manifest_path) != expected_manifest_sha256:
        raise ValueError('V6 runtime manifest SHA mismatch')
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('ready') is not True or manifest.get('schema_version') != 1
            or manifest.get('project_version') != 'xiaoyou_v6'
            or manifest.get('model_id') != 'xiaoyou01'
            or manifest.get('voice_id') != VOICE_ID
            or manifest.get('backend') != 'tensorrt_fp32'
            or manifest.get('precision') != 'FP32'
            or manifest.get('sample_rate') != 24000
            or manifest.get('global_step') != GLOBAL_STEP):
        raise ValueError('Wrong V6 GPU runtime bundle identity')
    files = manifest.get('files')
    if not isinstance(files, dict) or not files or MANIFEST in files:
        raise ValueError('Missing or circular V6 file manifest')
    terms = files.get(TERMS_FILE)
    if not isinstance(terms, dict) or terms.get('sha256') != TERMS_SHA:
        raise ValueError('Missing or incorrect pinned V6 lexicon in bundle manifest')
    for vid, expected_sha in VOICEPACK_FILE_SHAS.items():
        vp_entry = files.get(f'styles/{vid}.npy')
        if not isinstance(vp_entry, dict) or vp_entry.get('sha256') != expected_sha:
            raise ValueError('Missing or incorrect pinned V6 voicepack in bundle manifest: ' + vid)
    declared = {MANIFEST}
    total = 0
    for name, item in files.items():
        name = _relative(name)
        if not isinstance(item, dict):
            raise ValueError('Invalid V6 file declaration')
        size = item.get('bytes')
        if type(size) is not int or not 0 < size <= MAX_FILE_BYTES:
            raise ValueError('Invalid V6 file size')
        total += size
        expected = _digest(item.get('sha256'), name)
        path = root / name
        if path.is_symlink() or not path.is_file() or root.resolve() not in path.resolve().parents:
            raise ValueError('Missing or escaping V6 file')
        try:
            _verify_pinned_file(path, {'size': size, 'sha256': expected})
        except ValueError as error:
            raise ValueError('V6 file integrity mismatch: ' + name) from error
        declared.add(name)
    if total > MAX_BUNDLE_BYTES:
        raise ValueError('V6 bundle exceeds the fixed extraction bound')
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlinks are not accepted in V6 bundles')
        if path.is_file() and path.relative_to(root).as_posix() not in declared:
            raise ValueError('Undeclared file in V6 bundle')
    # Schema/weights/frontend/typed IO and GPU long-profile acceptance are checked
    # again by the GPU backend; a successful download is not numerical acceptance.
    return root


@contextmanager
def _lock(path):
    with path.open('a+b') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)



def resolve_runtime_manifest_pin(explicit=None, *, jetpack_major=None):
    """Resolve only an external cfg/env/fixed-Git release pin, never bundle content."""
    release = _model_release(jetpack_major)
    supplied = [value for value in (explicit, os.environ.get('XIAOYOU_V6_RUNTIME_MANIFEST_SHA256'),
                                   release['runtime_manifest_sha256']) if value]
    pins = {_digest(value, 'runtime manifest') for value in supplied}
    if not pins:
        raise ValueError('An external fixed V6 runtime manifest SHA is required')
    if len(pins) != 1:
        raise ValueError('Configured runtime manifest SHA declarations disagree')
    return pins.pop()


def _validate_source_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Model archive URL must be HTTP(S) without embedded credentials')
    return url


def _release_from_environment(jetpack_major=None):
    release = _model_release(jetpack_major)
    expected = _digest(os.environ.get('XIAOYOU_V6_ASSET_SHA256') or release['asset_sha256'], 'model archive')
    try:
        size = int(os.environ.get('XIAOYOU_V6_ASSET_BYTES') or release['asset_bytes'])
    except (TypeError, ValueError):
        raise ValueError('A fixed model archive byte count is required') from None
    if not 0 < size <= MAX_BUNDLE_BYTES:
        raise ValueError('Model archive byte count is outside the supported bound')
    filename = _relative(os.environ.get('XIAOYOU_V6_MODELSCOPE_FILE') or release['modelscope_file'])
    mirror = os.environ.get('XIAOYOU_V6_INTERNAL_TEST_ASSET_URL')
    if mirror:
        if os.environ.get('XIAOYOU_V6_ALLOW_INTERNAL_TEST_ASSETS') != '1':
            raise ValueError('Internal model mirrors require the explicit test opt-in')
        _validate_source_url(mirror)
        if '{file}' in mirror:
            sources = [mirror]
        elif '?' not in mirror and '/' in mirror:
            base, fname = mirror.rsplit('/', 1)
            sources = [base]
            filename = _relative(fname)
        else:
            sources = [mirror]
    else:
        from utils.model_downloader import COS_BASE

        cos_base = _validate_source_url((os.environ.get('XIAOYOU_V6_COS_BASE_URL') or f'{COS_BASE}/xiaoyou01').rstrip('/'))
        repo = os.environ.get('XIAOYOU_V6_MODELSCOPE_REPO') or release['modelscope_repo']
        revision = os.environ.get('XIAOYOU_V6_MODELSCOPE_REVISION') or release['modelscope_revision'] or ''
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*', repo):
            raise ValueError('A fixed ModelScope repository is required')
        if not re.fullmatch(r'[0-9a-fA-F]{40,64}', revision):
            raise ValueError('ModelScope revision must be an immutable commit, never a branch')
        modelscope_template = _validate_source_url(
            'https://modelscope.cn/api/v1/models/' + quote(repo, safe='/')
            + '/repo?' + urlencode({'Revision': revision}) + '&FilePath={file}'
        )
        sources = [cos_base, modelscope_template]
    return sources, filename, size, expected


def _download(url, path, expected_size, expected_sha256, *, progress_cb=None):
    """Fetch one pinned file through the shared verified downloader."""
    from utils.model_downloader import _fetch_pinned_file

    _validate_source_url(url)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _fetch_pinned_file(
        'xiaoyou01',
        url,
        str(path),
        {'size': int(expected_size), 'sha256': _digest(expected_sha256, 'archive')},
        label=path.name,
        progress_cb=progress_cb,
    )


def _extract(archive_path, destination, verified_sha=None):
    if verified_sha == _MODEL_RELEASE['asset_sha256']:
        from utils.model_downloader import _extract_verified_tar

        # The published archive has reviewed, bounded regular members. Only
        # use its digest from the completed size- and SHA-checked download.
        _extract_verified_tar(str(archive_path), str(destination))
        for path in destination.rglob('*'):
            if path.is_file():
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
        return

    # An alternate archive can use a different container layout and headers.
    # Enforce the member/count/expanded-size bounds before writing each file.
    total = 0
    seen = set()
    with tarfile.open(archive_path, 'r:*') as archive:
        for member_number, member in enumerate(archive, 1):
            if member_number > 4096:
                raise ValueError('Too many archive members')
            name = member.name.rstrip('/') if member.isdir() else member.name
            name = _relative(name)
            if name in seen:
                raise ValueError('Duplicate archive member')
            seen.add(name)
            target = destination / name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile() or member.issym() or member.islnk():
                raise ValueError('Only ordinary V6 files/directories are accepted')
            if not 0 < member.size <= MAX_FILE_BYTES:
                raise ValueError('Archive member size is outside the fixed bound')
            total += member.size
            if total > MAX_BUNDLE_BYTES:
                raise ValueError('Archive uncompressed size exceeds the fixed bound')
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError('Missing archive member data')
            with source, target.open('xb') as stream:
                shutil.copyfileobj(source, stream, length=1024 * 1024)
                stream.flush()
                os.fsync(stream.fileno())


def ensure_runtime_bundle(model_dir=None, expected_manifest_sha256=None, *, jetpack_major=None,
                          progress_cb=None, stage_cb=None):
    """Return a fully rehashed local bundle; fail closed on any missing pin or mismatch.

    ModelScope repo/revision/archive size/SHA are required only for a cold download.
    A preprovisioned offline bundle is accepted only with the same external manifest
    SHA and complete per-file verification. Existing unknown content is never erased.
    """
    expected = resolve_runtime_manifest_pin(expected_manifest_sha256, jetpack_major=jetpack_major)
    root = Path(model_dir or os.environ.get('XIAOYOU_V6_MODEL_DIR') or '/models/01yuewen').expanduser()
    if root.is_symlink():
        raise ValueError('V6 model root must not be a symlink')
    root = root.resolve()
    if root == root.parent or root.name in ('models', '', '.', '..'):
        raise ValueError('A dedicated V6 model subdirectory is required')
    if root.exists() and any(root.iterdir()):
        return _verified_bundle(root, expected)
    from utils.model_downloader import _fetch_pinned_file, ensure_verified_bundle

    sources, filename, size, archive_sha = _release_from_environment(jetpack_major)
    major = jetpack_major if jetpack_major is not None else detect_jetpack_major()
    jp_tag = 'jp511' if major == 5 else 'jp61'
    root.parent.mkdir(parents=True, exist_ok=True)
    with _lock(root.parent / ('.' + root.name + '.xiaoyou-v6.lock')):
        if root.exists() and any(root.iterdir()):
            return _verified_bundle(root, expected)
        with tempfile.TemporaryDirectory(prefix='.' + root.name + '.install-', dir=root.parent) as temp:
            temp = Path(temp)
            download_dir = temp / 'download'
            download_dir.mkdir()
            staging = temp / 'bundle'
            staging.mkdir()
            metadata = {'size': size, 'sha256': archive_sha}
            if len(sources) == 1 and '?' in sources[0] and '{file}' not in sources[0]:
                archive = download_dir / filename
                _fetch_pinned_file(
                    f'xiaoyou01/{jp_tag}', sources[0], str(archive),
                    metadata, label=filename, progress_cb=progress_cb,
                )
            else:
                paths = ensure_verified_bundle(
                    f'xiaoyou01/{jp_tag}',
                    str(download_dir),
                    sources,
                    {filename: metadata},
                    progress_cb=progress_cb,
                )
                archive = Path(paths[filename])
            if stage_cb is not None:
                with suppress(Exception):
                    stage_cb('extract')
            _extract(archive, staging, archive_sha)
            _verified_bundle(staging, expected)
            os.replace(staging, root)  # Complete verified tree, same filesystem.
    return root
