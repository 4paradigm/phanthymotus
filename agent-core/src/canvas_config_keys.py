"""Legacy config keys are unescaped; resolve ambiguous shared keys conservatively."""

PREFIX = 'tool_config:'


def tool_config_key(mcp_id, tool_name, instance_id=''):
    base = f'{PREFIX}{mcp_id}:{tool_name}'
    return f'{base}:{instance_id}' if instance_id else base


def shared_rows(rows, cards, devices):
    known = set()
    instances = set()
    for card in cards:
        if card.get('mcpId') and card.get('toolName'):
            known.add(tool_config_key(card['mcpId'], card['toolName']))
            if card.get('id'):
                instances.add(tool_config_key(card['mcpId'], card['toolName'], card['id']))
    for device in devices:
        for tool in device.get('tools') or []:
            name = tool.get('name') if isinstance(tool, dict) else tool
            if device.get('id') and isinstance(name, str) and name:
                known.add(tool_config_key(device['id'], name))
    return {key: value for key, value in rows.items() if key.startswith(PREFIX)
            and key not in instances and (key in known or key[len(PREFIX):].count(':') == 1)}
