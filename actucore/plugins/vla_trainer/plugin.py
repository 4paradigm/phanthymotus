"""A management-only client for the configured OpenPI worker. No ROS or model runtime."""
from __future__ import annotations

from concurrent.futures import Future, TimeoutError as Pending
from hashlib import sha256
import http.client
import ipaddress
import json
import os
from pathlib import Path
import re
import ssl
import threading
from urllib.parse import urlsplit


SLOTS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')
ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}')
CAM_KEY = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}')
LONG_TIMEOUT = 600
QUICK_REPLY = .3  # Agent Core's direct RPC times out in 5s; data transfers need their own receipt.
MAX_REPLY = 1024 * 1024
_RFC1918 = tuple(ipaddress.IPv4Network(net) for net in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16'))
ACTIONS = {
    'info': (), 'start': (), 'stop': (), 'config': (), 'list_episodes': (),
    'upload_episode': ('episode_id',), 'create_dataset': ('train', 'val', 'camera_map', 'fps'),
    'operation_status': ('operation_id',),
    'submit_job': ('request_id', 'dataset_version', 'recipe', 'camera_map', 'gpu_ids', 'steps'),
    'job_status': ('job_id',), 'cancel_job': ('job_id',),
    'deploy_model': ('request_id', 'model_version', 'gpu_ids'),
    'deployment_status': ('deployment_id',), 'delete_deployment': ('deployment_id',),
}
_OPTIONAL_PARAMS = {'recipe', 'fps'}
READ_ONLY = {'info', 'list_episodes', 'operation_status', 'job_status', 'deployment_status'}
_UNCONFIGURED = 'configure the dedicated worker endpoint and management bearer on this host'
DESCRIPTIONS = {
    'info': '查看训练卡状态（无凭据）', 'list_episodes': '列出本机录制目录中的 episode 摘要，不访问训练服务',
    'upload_episode': '上传本机封存 M1 raw 或 Recorder ZIP；仅可传 episode_id',
    'create_dataset': '冻结训练/验证划分与相机特征；可选整数 fps（1–120），不训练',
    'operation_status': '查询本机上传/编译回执',
    'submit_job': '提交后台训练，返回 job_id；重试时复用相同 request_id 与参数', 'job_status': '查询训练状态',
    'cancel_job': '申请取消指定训练', 'deploy_model': '为候选模型申请独立部署，不激活机器人控制',
    'deployment_status': '查看部署状态', 'delete_deployment': '删除指定候选部署',
}


def _guard(ok, message):
    if not ok:
        raise ValueError(message)


def _valid_id(value):
    return isinstance(value, str) and ID.fullmatch(value) is not None


def _valid_key(value):
    return isinstance(value, str) and (value == '' or re.fullmatch(r'[!-~]{16,512}', value) is not None)


def _contains_secret(data, key):
    if isinstance(data, dict):
        return any(key in k or _contains_secret(v, key) for k, v in data.items())
    if isinstance(data, list):
        return any(_contains_secret(v, key) for v in data)
    return isinstance(data, str) and key in data


def _origin(endpoint, *, local_only=False):
    _guard(isinstance(endpoint, str) and endpoint.isascii() and
           not any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in r'\?#%@' for c in endpoint),
           'invalid configured worker origin')
    try:
        u = urlsplit(endpoint)
        host, port = u.hostname, u.port
    except ValueError:
        raise ValueError('invalid configured worker origin or port') from None
    _guard(u.scheme in ('http', 'https') and host and u.path in ('', '/') and
           re.fullmatch(r'(?:\[[a-fA-F0-9:.]+\]|[a-zA-Z0-9._-]+)(?::[0-9]+)?', u.netloc),
           'worker endpoint must be an HTTP(S) origin only')
    _guard(port != 0, 'invalid worker port')
    if u.scheme == 'http' or local_only:
        error = 'expected a literal loopback or RFC1918 IPv4 worker address'
        if host == 'localhost':
            host = '127.0.0.1'  # keep the existing loopback alias without DNS
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(error) from None
        literal = str(addr)
        loopback = addr.is_loopback and (not local_only or literal in ('127.0.0.1', '::1'))
        if addr.version == 4:
            _guard(host == literal and not u.netloc.startswith('[') and
                   (loopback or any(addr in net for net in _RFC1918)), error)
        else:
            _guard(literal == '::1', error)  # never admit IPv4-mapped syntax via is_loopback
        host = literal
    _guard(not local_only or port is not None, 'private worker origin requires an explicit port')
    return u.scheme, host, port


def _args(action, args):
    a = {k: v for k, v in args.items() if k not in ('action', 'instance_id', '_trace_id')}
    if action == 'submit_job':
        a.setdefault('recipe', 'pi05_lora')
    allowed = set(ACTIONS[action])
    _guard(allowed - _OPTIONAL_PARAMS <= a.keys() <= allowed, 'unexpected or missing action arguments')
    if 'fps' in a:
        fps = a['fps']
        _guard(type(fps) is int and 1 <= fps <= 120, 'fps must be an integer between 1 and 120')
    for k in ('request_id', 'episode_id', 'job_id', 'deployment_id', 'operation_id', 'model_version', 'dataset_version'):
        if k in a:
            _guard(_valid_id(a[k]), 'invalid ' + k)
    if 'train' in a:
        for k in ('train', 'val'):
            v = a[k]
            _guard(isinstance(v, list) and 0 < len(v) <= 10000 and all(_valid_id(x) for x in v)
                   and len(v) == len(set(v)), 'expected a nonempty list of distinct episode IDs in ' + k)
        _guard(set(a['train']).isdisjoint(a['val']), 'train and val overlap')
    if 'camera_map' in a:
        m = a['camera_map']
        _guard(isinstance(m, dict) and 1 <= len(m) <= 3 and
               all(isinstance(k, str) and CAM_KEY.fullmatch(k) and slot in SLOTS for k, slot in m.items()) and
               len(set(m.values())) == len(m), 'camera_map requires 1–3 distinct raw keys and unique standard slots')
    if 'gpu_ids' in a:
        g = a['gpu_ids']
        _guard(isinstance(g, list) and 0 < len(g) <= 256 and all(type(i) is int and i >= 0 for i in g)
               and len(set(g)) == len(g), 'expected explicit distinct nonnegative gpu_ids')
    if 'steps' in a:
        _guard(a['recipe'] == 'pi05_lora' and type(a['steps']) is int and a['steps'] > 0,
               'use recipe pi05_lora and a positive integer step count')
    return a


class VLATrainerPlugin:
    PREFIX = 'vlatrainer'

    def __init__(self, plugin_cfg, executor=None, *, recording_root=None, local_only=False):
        root = plugin_cfg.get('recording_root', '/recordings/vla') if recording_root is None else recording_root
        _guard(isinstance(root, (str, Path)) and Path(root).is_absolute(), 'invalid configured recording root')
        self._root = Path(root)  # host configuration, never from a tool argument
        self._local_only = local_only
        endpoint = plugin_cfg.get('endpoint')
        origin = None if endpoint in (None, '') else _origin(endpoint, local_only=local_only)
        key = plugin_cfg.get('api_key')
        if key in (None, ''):
            env_key = os.environ.get('ACTUCORE_VLA_TRAINER_API_KEY', '')
            # A malformed environment fallback must not break the default-enabled bundle.
            key = env_key if _valid_key(env_key) else ''
        _guard(_valid_key(key), 'invalid configured management bearer')
        self._base_origin = self._origin = origin
        self._base_key = self._key = key
        self._running = False
        self._lock = threading.Lock()
        self._receipts = {}

    def get_tools(self):
        ident = {'type': 'string', 'pattern': '^' + ID.pattern + '$'}
        ids = {'type': 'array', 'items': ident, 'minItems': 1, 'uniqueItems': True}
        props = {k: ident for k in ('episode_id', 'request_id', 'operation_id', 'job_id', 'deployment_id',
                                     'dataset_version', 'model_version', 'instance_id')}
        props.update(action={'type': 'string', 'enum': list(ACTIONS)}, train=ids, val=ids,
                     fps={'type': 'integer', 'minimum': 1, 'maximum': 120},
                     camera_map={'type': 'object', 'minProperties': 1, 'maxProperties': 3,
                                 'additionalProperties': {'enum': list(SLOTS)}}, recipe={'enum': ['pi05_lora']},
                     steps={'type': 'integer', 'minimum': 1}, gpu_ids={'type': 'array', 'minItems': 1,
                         'uniqueItems': True, 'items': {'type': 'integer', 'minimum': 0}})
        actions = {k: {'params': list(v), 'required': [p for p in v if p not in _OPTIONAL_PARAMS],
                       'description': DESCRIPTIONS[k]}
                   for k, v in ACTIONS.items() if k not in ('start', 'stop', 'config')}
        for action in READ_ONLY:
            actions[action]['readOnly'] = True
        return [{'name': self.PREFIX, 'type': 'processor', 'multiInstance': False, 'topic_in': [], 'topic_out': [],
                  'description': '管理显式绑定的训练服务；只处理数据、训练和候选部署，不发布 ROS 命令。',
                  'inputSchema': {'type': 'object', 'properties': props, 'required': ['action'],
                                  'additionalProperties': False, 'x-action-params': actions},
                  'configSchema': {'type': 'object', 'properties': {
                      'endpoint': {'type': 'string', 'scope': 'shared', 'x-sensitive': True},
                      'api_key': {'type': 'string', 'scope': 'shared', 'format': 'password'},
                  }, 'required': []}}]

    def _config(self, args):
        def refused(reason):
            return {'state': 'error', 'status': 422, 'adapter_ok': False, 'error': reason}

        if args.keys() - {'action', 'instance_id', '_trace_id', 'endpoint', 'api_key'}:
            return refused('unexpected config argument')
        with self._lock:
            origin, key = self._origin, self._key
            if 'endpoint' in args:
                endpoint = args['endpoint']
                try:
                    origin = (self._base_origin if endpoint in (None, '')
                              else _origin(endpoint, local_only=self._local_only))
                except ValueError as exc:
                    return refused(str(exc))
            if 'api_key' in args:
                key = args['api_key']
                if key in (None, ''):
                    key = self._base_key
                if not _valid_key(key):
                    return refused('invalid configured management bearer')
            self._origin, self._key = origin, key
            return {'state': 'running' if self._running else 'idle', 'configured': bool(origin and key)}

    def _request(self, binding, method, path, *, payload=None, archive=None, timeout=4):
        (scheme, host, port), key = binding
        # No URL opener: no environment proxy, ambient credentials, redirects, or per-request origin.
        if scheme == 'https':
            # Honor process trust (SSL_CERT_FILE) and verify the configured DNS name or IP SAN.
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, blocksize=65536,
                                               context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout, blocksize=65536)
        body = None
        headers = {'Authorization': 'Bearer ' + key, 'Accept': 'application/json'}
        if archive is not None:
            body, size, digest, content_type = archive
            headers.update({'Content-Type': content_type, 'Content-Length': str(size), 'X-Content-SHA256': digest})
        elif payload is not None:
            body = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
            headers['Content-Type'] = 'application/json'
        try:
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                return {'state': 'error', 'status': response.status, 'error': 'worker rejected request (redirects are not followed)'}
            raw = response.read(MAX_REPLY + 1)
            if len(raw) > MAX_REPLY:
                raise ValueError('oversized worker reply')
            reply = json.loads(raw)
            if not isinstance(reply, dict) or _contains_secret(reply, key):
                raise ValueError('invalid or sensitive worker reply')
            return reply
        finally:
            conn.close()

    def _execute(self, action, a, binding):
        try:
            if action == 'upload_episode':
                from .archive import episode_archive
                with episode_archive(self._root, a['episode_id']) as archive:
                    return self._request(binding, 'PUT', '/v1/episodes/' + a['episode_id'],
                                         archive=archive, timeout=LONG_TIMEOUT)
            if action == 'create_dataset':
                return self._request(binding, 'POST', '/v1/datasets', payload=a, timeout=LONG_TIMEOUT)
            if action == 'submit_job':
                return self._request(binding, 'POST', '/v1/jobs', payload=a)
            if action == 'deploy_model':
                return self._request(binding, 'POST', '/v1/deployments', payload=a)
            if action in ('job_status', 'cancel_job'):
                path = '/v1/jobs/' + a['job_id']
                if action == 'cancel_job':
                    return self._request(binding, 'POST', path + '/cancel')
                return self._request(binding, 'GET', path)
            return self._request(binding, 'DELETE' if action == 'delete_deployment' else 'GET',
                                 '/v1/deployments/' + a['deployment_id'])
        except (OSError, http.client.HTTPException):
            return {'state': 'error', 'error': 'transport or local I/O failed; outcome unknown, retry the identical request'}
        except Exception:
            # Raw errors, HTTP reply bodies and filenames may contain secrets. Never relay or log them.
            return {'state': 'error', 'error': 'raw validation or worker response failed'}

    def _operation(self, action, args):
        key = 'op-' + sha256(json.dumps([action, args], sort_keys=True).encode()).hexdigest()
        worker = None
        with self._lock:
            binding = (self._origin, self._key)  # pin both fields before any archive I/O
            if not all(binding):
                return {'state': 'error', 'error': _UNCONFIGURED}
            future = self._receipts.get(key)
            if action == 'operation_status':
                key = args['operation_id']
                future = self._receipts.get(key)
                if future is None:
                    return {'state': 'error', 'error': 'unknown local operation; retry the identical upload/dataset request'}
            elif future is None or future.done():
                if any(not f.done() for f in self._receipts.values()):
                    return {'state': 'error', 'status': 409, 'error': 'another upload or compilation is in progress'}
                self._receipts.pop(key, None)
                if len(self._receipts) >= 32:
                    self._receipts.pop(next(iter(self._receipts)))
                future = self._receipts[key] = Future()
                worker = threading.Thread(target=lambda: future.set_result(self._execute(action, args, binding)),
                                          name='vla-trainer-client', daemon=True)
        if worker is not None:
            worker.start()
        try:
            return future.result(timeout=0 if action == 'operation_status' else QUICK_REPLY)
        except Pending:
            return {'state': 'in_progress', 'operation_id': key}

    def dispatch(self, name, args):
        if not isinstance(args, dict):
            return {'state': 'error', 'status': 422, 'error': 'expected an argument object'}
        action = args.get('action', name)
        if not isinstance(action, str) or action not in ACTIONS:
            return {'state': 'error', 'error': 'unknown management action'}
        if action == 'config':
            return self._config(args)
        try:
            a = _args(action, args)
        except ValueError as exc:
            return {'state': 'error', 'status': 422, 'error': str(exc)}
        if action in ('info', 'start', 'stop'):
            with self._lock:
                if action != 'info':
                    self._running = action == 'start'
                return {'state': 'running' if self._running else 'idle',
                        'configured': bool(self._origin and self._key), 'topic_in': [], 'topic_out': []}
        if action == 'list_episodes':
            from .archive import list_episodes
            try:
                listing = list_episodes(self._root)
            except (OSError, ValueError):
                return {'state': 'error', 'error': 'unable to inspect recording directory'}
            with self._lock:
                return {'state': 'running' if self._running else 'idle',
                        'configured': bool(self._origin and self._key), **listing}
        if action in ('upload_episode', 'create_dataset', 'operation_status'):
            return self._operation(action, a)
        with self._lock:
            binding = (self._origin, self._key)
        if not all(binding):
            return {'state': 'error', 'error': _UNCONFIGURED}
        return self._execute(action, a, binding)
