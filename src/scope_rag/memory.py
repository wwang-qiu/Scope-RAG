"""有界本机会话：只保留近期用户问题用于消歧，不把旧答案当作检索证据。"""

from collections import OrderedDict
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4


@dataclass
class Session:
    scope: tuple
    touched: float
    turns: list[str] = field(default_factory=list)


class SessionStore:
    # 功能：设置会话数量、保留时间和历史轮数上限，避免无限保存用户输入。
    def __init__(self, *, capacity=128, ttl=1800, max_turns=6, clock=monotonic):
        self.capacity, self.ttl, self.max_turns, self.clock = capacity, ttl, max_turns, clock
        self.sessions = OrderedDict()

    # 功能：过期清理并按不变的范围读取上下文；范围变动会清空该会话历史。
    def open(self, session_id, scope):
        now = self.clock()
        for key in list(self.sessions):
            if now - self.sessions[key].touched >= self.ttl:
                del self.sessions[key]
        sid = session_id or str(uuid4())
        if sid not in self.sessions or self.sessions[sid].scope != scope:
            self.sessions[sid] = Session(scope, now)
        self.sessions[sid].touched = now
        self.sessions.move_to_end(sid)
        while len(self.sessions) > self.capacity:
            self.sessions.popitem(last=False)
        return sid, list(self.sessions[sid].turns)

    # 功能：只提交成功处理的独立用户问题；历史不包含模型答案和引用正文。
    def remember(self, sid, question):
        if sid in self.sessions:
            session = self.sessions[sid]
            session.turns = [*session.turns, question[:2000]][-self.max_turns :]
            session.touched = self.clock()

    # 功能：响应新建会话操作，立即删除该会话上下文。
    def forget(self, sid):
        self.sessions.pop(sid, None)

    # 功能：服务退出时清空所有短期会话，不做磁盘持久化。
    def clear(self):
        self.sessions.clear()
