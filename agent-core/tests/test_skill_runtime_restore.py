"""技能加载状态（activate_skill）跨重启保留。

重启续跑会把会话历史连同里面的 activate_skill 调用读回来。加载状态以前只在内存里，
重启后 `/api/skills/active` 是空的，模型却以为技能还在、不再激活，按通用行为跑
（天轶 interview-exam-guide、U1 u1pro-frontdesk 两次复现）。

"重启"用一份独立加载的 event/skills.py 模拟：新进程导入模块时读库，不碰
sys.modules 里那一份，整套测试同进程跑也不串状态。

Run: cd agent-core && python -m pytest tests/test_skill_runtime_restore.py -q
"""
import asyncio
import importlib.util
import os
import pathlib
import sys
import tempfile

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
os.environ.setdefault('DB_PATH', os.path.join(tempfile.mkdtemp(), 'skill-restore.db'))

import config  # noqa: E402

SLUG = 'frontdesk'


def boot():
    """一次进程启动：重新执行 event/skills.py 的模块级代码。"""
    spec = importlib.util.spec_from_file_location('skills_boot', SRC / 'event' / 'skills.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def store(monkeypatch):
    data = {'skills': {'installed': [
        {'slug': SLUG, 'name': '前台', 'oneLiner': '接待访客',
         'instruction': 'v1', 'active': True}]}}
    monkeypatch.setattr(config, 'main', data)
    return data


def test_loaded_skill_survives_restart_with_the_installed_instruction(store):
    before = boot()
    asyncio.run(before.Tools().activate_skill(SLUG))
    # 停机期间技能升级：恢复的是加载状态，指令取当前已安装的版本
    store['skills']['installed'][0]['instruction'] = 'v2'

    after = boot()

    assert after._runtime_activated == {SLUG}
    assert [s['instruction'] for s in after.get_active_skills()] == ['v2']


@pytest.mark.parametrize('unload', [
    lambda m: asyncio.run(m.Tools().deactivate_skill(SLUG)),   # 模型停用
    lambda m: m.active_skills.discard(SLUG),                     # 网页停用 / 卸载 / 换方案
], ids=['deactivate_skill', 'ui_discard'])
def test_unloading_survives_restart(store, unload):
    before = boot()
    asyncio.run(before.Tools().activate_skill(SLUG))
    unload(before)

    after = boot()
    assert after._runtime_activated == set()
    assert store['skills_runtime_activated'] == []
    after.active_skills.add(SLUG)
    assert after.get_active_skills() == []


@pytest.fixture
def reset_skills():
    """event 包导入时读真实配置（reset_config 里会懒导入它），得在 store 换掉
    config.main 之前导入。"""
    pytest.importorskip('fastapi')
    import event  # noqa: F401
    from api.config import ResetRequest, reset_config
    return lambda: asyncio.run(reset_config(ResetRequest(skills=True)))


@pytest.fixture
def api_actions(reset_skills):
    """在 store 换掉 config.main 之前导入 api.skills / api.config。"""
    from api.skills import uninstall_skill
    return {
        'uninstall': lambda: asyncio.run(uninstall_skill({'slug': SLUG})),
        'reset': reset_skills,
    }


def test_config_reset_unloads_skills_across_restart(reset_skills, store):
    asyncio.run(boot().Tools().activate_skill(SLUG))

    reset_skills()

    after = boot()
    assert after._runtime_activated == set()
    assert store['skills_runtime_activated'] == []
    after.active_skills.add(SLUG)
    assert after.get_active_skills() == []


@pytest.mark.parametrize('action', ['uninstall', 'reset'])
def test_runtime_write_failure_leaves_skills_config_untouched(
    api_actions, store, monkeypatch, action,
):
    class FailOnRuntimeKey(dict):
        def __setitem__(self, key, value):
            if key == 'skills_runtime_activated':
                raise OSError('database is locked')
            super().__setitem__(key, value)

    failing = FailOnRuntimeKey(store, skills_runtime_activated=[SLUG])
    monkeypatch.setattr(config, 'main', failing)

    with pytest.raises(OSError):
        api_actions[action]()

    assert len(failing['skills']['installed']) == 1
    assert failing['skills']['installed'][0]['slug'] == SLUG
    assert failing['skills']['installed'][0]['active'] is True


def test_skill_hidden_while_down_is_not_loaded_after_restart(store):
    asyncio.run(boot().Tools().activate_skill(SLUG))
    store['skills']['installed'][0]['active'] = False

    assert boot().get_active_skills() == []


class _ReadOnlyStore(dict):
    def __setitem__(self, key, value):
        raise OSError('database is locked')


def test_failed_write_leaves_the_skill_unloaded(monkeypatch):
    monkeypatch.setattr(config, 'main', _ReadOnlyStore(
        skills={'installed': [{'slug': SLUG, 'name': '前台', 'instruction': 'v1',
                               'active': True}]}))
    module = boot()

    result = asyncio.run(module.Tools().activate_skill(SLUG))
    assert '保存加载状态失败' in result
    assert module._runtime_activated == set()


def test_failed_write_on_deactivate_keeps_the_skill_loaded(store, monkeypatch):
    module = boot()
    asyncio.run(module.Tools().activate_skill(SLUG))
    monkeypatch.setattr(config, 'main', _ReadOnlyStore(store))

    result = asyncio.run(module.Tools().deactivate_skill(SLUG))
    assert '保存加载状态失败' in result
    assert module._runtime_activated == {SLUG}


def test_discard_unloads_before_hiding_so_partial_failure_does_not_leak(store, monkeypatch):
    class FailOnSkillsKey(dict):
        def __setitem__(self, key, value):
            if key == 'skills':
                raise OSError('database is locked')
            super().__setitem__(key, value)

    module = boot()
    asyncio.run(module.Tools().activate_skill(SLUG))
    failing = FailOnSkillsKey(store)
    monkeypatch.setattr(config, 'main', failing)

    with pytest.raises(OSError):
        module.active_skills.discard(SLUG)
    assert module._runtime_activated == set()
    assert failing[module._RUNTIME_KEY] == []


def test_set_runtime_activated_accepts_the_backing_set_itself(store):
    module = boot()
    asyncio.run(module.Tools().activate_skill(SLUG))

    module.set_runtime_activated(module._runtime_activated)

    assert module._runtime_activated == {SLUG}
    assert store[module._RUNTIME_KEY] == [SLUG]
