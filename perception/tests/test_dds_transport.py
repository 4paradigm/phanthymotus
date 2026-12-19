"""Unit tests for Fast DDS loopback profile rewriting."""
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from utils.dds_transport import receive_environment


LOOPBACK_PROFILE = """<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>loopback_udp</transport_id>
      <type>UDPv4</type>
      <interfaceWhiteList>
        <address>127.0.0.1</address>
      </interfaceWhiteList>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="loopback_participant" is_default_profile="true">
    <rtps>
      <useBuiltinTransports>false</useBuiltinTransports>
      <userTransports>
        <transport_id>loopback_udp</transport_id>
      </userTransports>
    </rtps>
  </participant>
</profiles>
"""


def test_receive_environment_preserves_fastdds_namespace_without_ns0_prefix(monkeypatch, tmp_path):
    src = tmp_path / 'fastdds-loopback.xml'
    src.write_text(LOOPBACK_PROFILE, encoding='utf-8')
    monkeypatch.setenv('FASTRTPS_DEFAULT_PROFILES_FILE', str(src))

    out_dir = tmp_path / 'private'
    out_dir.mkdir()
    env = receive_environment(out_dir)

    rewritten = Path(env['FASTRTPS_DEFAULT_PROFILES_FILE'])
    assert rewritten != src and rewritten.is_file()
    raw = rewritten.read_text(encoding='utf-8')
    assert 'ns0:' not in raw
    assert 'xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"' in raw

    tree = ET.parse(rewritten)
    assert int(tree.find('.//{*}receiveBufferSize').text) >= 1048576
    assert tree.find('.//{*}interfaceWhiteList/{*}address').text == '127.0.0.1'
    assert tree.find('.//{*}useBuiltinTransports').text == 'false'
    assert tree.find('.//{*}userTransports/{*}transport_id').text == 'loopback_udp'


def test_receive_environment_raises_runtime_error_on_malformed_xml(monkeypatch, tmp_path):
    bad = tmp_path / 'malformed.xml'
    bad.write_text('<profiles><broken', encoding='utf-8')
    monkeypatch.setenv('FASTRTPS_DEFAULT_PROFILES_FILE', str(bad))

    with pytest.raises(RuntimeError, match='DDS profile is not valid XML'):
        receive_environment(tmp_path)
