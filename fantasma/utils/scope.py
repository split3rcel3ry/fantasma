"""Scope matching — one function, used everywhere a host is checked against
a program's allowed-domains list.

Scope entries come straight from platform scrapers (platforms/hackerone.py
etc.) as either a bare domain ("example.com") or a wildcard asset exactly as
the platform's API returns it ("*.example.com") — see
BountyProgram.all_domains (models/program.py). A wildcard keeps its literal
"*." prefix in that list; this function is the one place that strips it
before matching, so every subdomain the wildcard actually covers is
recognized as in-scope.
"""
from __future__ import annotations

import ipaddress


def _ip(value):
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _net(value):
    if "/" not in value:
        return None
    try:
        return ipaddress.ip_network(value, strict=False)
    except ValueError:
        return None


def host_in_scope(host: str, allowed_domains) -> bool:
    """True if `host` is covered by any entry in `allowed_domains`.

    A bare entry ("example.com") matches itself and any subdomain. A
    wildcard entry ("*.example.com") matches ONLY subdomains of example.com
    — never the bare apex itself, unless a separate bare entry also lists
    it. Programs commonly scope it exactly this way on purpose (e.g. the
    wildcard is eligible for bounty, the apex marketing site is not), so
    collapsing the two would silently waive a real scope restriction.

    An IP scope entry ("203.0.113.5") matches that exact address; a CIDR
    entry ("10.0.0.0/24", "2001:db8::/32") matches any address inside it.
    An in-scope *domain* never implicitly covers its resolved IP — that is a
    distinct asset (often a CDN or shared host), so it must be scoped
    explicitly. Likewise a hostname target never matches an IP/CIDR entry.
    """
    host = host.lower()
    host_ip = _ip(host)
    for d in allowed_domains:
        d = d.lower()
        net = _net(d)
        if net is not None:
            if host_ip is not None and host_ip in net:
                return True
            continue
        entry_ip = _ip(d)
        if entry_ip is not None:
            if host_ip is not None and host_ip == entry_ip:
                return True
            continue
        if d.startswith("*."):
            if host.endswith("." + d[2:]):
                return True
        elif host == d or host.endswith("." + d):
            return True
    return False
