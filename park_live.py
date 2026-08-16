"""上海迪士尼实时排队 / 开闭园：ThemeParks.wiki REST，不进 FAISS。"""
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

BASE = "https://api.themeparks.wiki"
DEST_KEYWORD = "shanghai disney"
PARK_NAME = "Shanghai Disneyland"
TIMEOUT = 15
TOP_N = 8

# 中文项目名 -> 英文名子串，用来匹配 live 里的 attraction
ALIASES = {
    "创极速光轮": "TRON Lightcycle",
    "创极速": "TRON Lightcycle",
    "七个小矮人": "Seven Dwarfs",
    "矿山车": "Seven Dwarfs",
    "翱翔": "Soaring",
    "加勒比": "Pirates of the Caribbean",
    "雷鸣山": "Roaring Rapids",
    "疯狂动物城": "Zootopia",
    "热力追踪": "Hot Pursuit",
    "小飞象": "Dumbo",
    "巴斯光年": "Buzz Lightyear",
    "小熊维尼": "Winnie the Pooh",
    "抱抱龙": "Rex",
}

_park_id = None


def _get(url: str) -> dict:
    """GET JSON；失败直接抛错，不编造数据。"""
    try:
        resp = requests.get(url, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise RuntimeError(f"ThemeParks.wiki 请求失败: {e}") from e
    if resp.status_code != 200:
        raise RuntimeError(f"ThemeParks.wiki HTTP {resp.status_code}: {url}")
    return resp.json()


def resolve_park_id() -> str:
    """从 /v1/destinations 按名称解析上海迪士尼乐园 id。"""
    global _park_id
    if _park_id:
        return _park_id
    data = _get(f"{BASE}/v1/destinations")
    dest = None
    for row in data.get("destinations") or []:
        name = (row.get("name") or "").lower()
        if DEST_KEYWORD in name:
            dest = row
            break
    if dest is None:
        raise RuntimeError("destinations 里找不到 Shanghai Disney Resort")
    for park in dest.get("parks") or []:
        if (park.get("name") or "") == PARK_NAME:
            _park_id = park["id"]
            return _park_id
    raise RuntimeError("找不到 Shanghai Disneyland 乐园 id")


def _wait_minutes(item: dict):
    """取待机队列候时（分钟），没有则 None。"""
    queue = item.get("queue") or {}
    standby = queue.get("STANDBY") or {}
    return standby.get("waitTime")


def _match_name(name: str, keyword: str) -> bool:
    """英文子串或中文别名命中即可。"""
    key = keyword.strip()
    if not key:
        return True
    name_l = name.lower()
    if key.lower() in name_l:
        return True
    for cn, en in ALIASES.items():
        if cn in key and en.lower() in name_l:
            return True
    return False


def _clock(iso_text: str) -> str:
    """2026-08-16T08:30:00+08:00 -> 08:30。"""
    return datetime.fromisoformat(iso_text).strftime("%H:%M")


def _today_hours(schedule: dict) -> dict:
    """取出今天的开闭园日程。"""
    tz = ZoneInfo(schedule.get("timezone") or "Asia/Shanghai")
    today = datetime.now(tz).date().isoformat()
    for row in schedule.get("schedule") or []:
        if row.get("date") == today:
            return row
    raise RuntimeError(f"日程里没有今天 {today} 的开闭园时间")


def get_park_live(attraction: str | None = None) -> str:
    """查实时排队和今日开闭园，返回给模型的字符串。"""
    park_id = resolve_park_id()
    live = _get(f"{BASE}/v1/entity/{park_id}/live")
    schedule = _get(f"{BASE}/v1/entity/{park_id}/schedule")
    hours = _today_hours(schedule)

    lines = [
        "数据来源：ThemeParks.wiki",
        f"乐园：{live.get('name')}",
        (
            f"今日开园：{_clock(hours['openingTime'])} "
            f"闭园：{_clock(hours['closingTime'])} "
            f"状态：{hours.get('type')}"
        ),
    ]

    items = live.get("liveData") or []
    keyword = (attraction or "").strip()
    if keyword:
        matched = [x for x in items if _match_name(x.get("name") or "", keyword)]
        if not matched:
            raise RuntimeError(f"没有匹配到项目：{keyword}")
        for item in matched:
            wait = _wait_minutes(item)
            wait_s = f"{wait} 分钟" if wait is not None else "暂无候时"
            lines.append(f"{item.get('name')} | 状态：{item.get('status')} | 候时：{wait_s}")
        return "\n".join(lines)

    attractions = [x for x in items if x.get("entityType") == "ATTRACTION"]
    ranked = [x for x in attractions if _wait_minutes(x) is not None]
    ranked.sort(key=lambda x: _wait_minutes(x), reverse=True)
    shown = ranked[:TOP_N]
    lines.append(f"排队最长的 {len(shown)} 项：")
    for item in shown:
        lines.append(
            f"{item.get('name')} | 状态：{item.get('status')} | 候时：{_wait_minutes(item)} 分钟"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(get_park_live("创极速光轮"))
    print("-" * 40)
    print(get_park_live())
