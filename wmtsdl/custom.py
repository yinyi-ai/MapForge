"""Shared custom tile service settings for the workbench and downloader."""

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


HEADER_AUTH = {"@bearer": ("Authorization", "Bearer "), "@api-key": ("X-API-Key", "")}
_KVP = set("service version request layer style format tilematrixset tilematrix tilerow tilecol".split())
_ALIASES = {"level": "z", "row": "y", "col": "x"}


def auth_options(param, token):
    if not token or param not in HEADER_AUTH:
        return {}
    header, prefix = HEADER_AUTH[param]
    # X-API-Key would otherwise follow redirects even to a different host.
    return {"headers": {header: prefix + token}, "allow_redirects": False}


def custom_source(url, param="tk"):
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.fragment:
        raise ValueError("请填写完整的 HTTP 或 HTTPS 图源地址，不含 # 片段")
    if parts.username is not None or "{" in parts.netloc.replace("{s}", ""):
        raise ValueError("请检查图源主机名，凭据请填写到密钥框")
    if param not in HEADER_AUTH and not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]{0,63}", param):
        raise ValueError("密钥参数名无效")
    url = re.sub(r"\{(level|row|col)\}", lambda m: "{" + _ALIASES[m[1].lower()] + "}", url, flags=re.I)
    parts = urlsplit(url)
    tags = set(re.findall(r"\{([^{}]+)\}", url.lower()))
    xyz = bool(tags & {"z", "x", "y", "-y"})
    if xyz:
        if not {"z", "x"} <= tags or not tags & {"y", "-y"}:
            raise ValueError("瓦片地址需要包含 {z}、{x} 和 {y} 或 {-y}")
        if "{tk}" in url and param in HEADER_AUTH:
            raise ValueError("使用请求头认证时，请移除地址里的 {tk}")
    else:
        # A copied GetCapabilities / GetTile URL already has WMTS controls.
        query = []
        for key, value in parse_qsl(parts.query, keep_blank_values=True):
            if key.lower() in _KVP:
                continue
            if value == "{tk}":
                if param != key or param in HEADER_AUTH:
                    raise ValueError("请移除地址中的密钥占位符，并选择对应的密钥参数")
                continue
            query.append((key, value))
        url = urlunsplit(parts._replace(query=urlencode(query)))
    provider = {"id": "custom", "name": "自定义服务", "tk_param": param, "is_custom": True}
    dataset = {"url": url, "label": "自定义 " + ("XYZ" if xyz else "WMTS"),
               "short": "custom", "xyz": xyz}
    return provider, dataset
