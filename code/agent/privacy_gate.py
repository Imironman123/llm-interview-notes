"""
智能体隐私门：情境完整性策略 + 最小化 + 披露账本
================================================

面试考点
--------
1. 为什么隐私判断不能交给模型：单次 99.5% 在 100 次调用后只剩 39% 安全
2. 情境完整性（CI）五参数怎么落成可执行规则
3. 工具调用前的策略检查：default deny、字段投影、红线规则
4. 最小化与脱敏的区别：投影在前，打码在后
5. 组合泄漏：为什么要维护跨调用的披露账本
6. k-匿名与「准标识符」的工程含义

核心思想
--------
模型负责「理解」，策略负责「允许」。

  模型输出 tool_call
      -> 信息类型已分类？（未分类即拒绝）
      -> 红线规则（营销、第三方主体）
      -> 允许规则 + 字段最小化
      -> 新接收者 + 敏感信息 -> 需要同意
      -> 都不匹配 -> 默认拒绝

运行：python code/agent/privacy_gate.py
"""

import re
from collections import Counter
from dataclasses import dataclass, field


SELF = "self"


# ------------------------------------------------------------------
# 数据结构
# ------------------------------------------------------------------

@dataclass(frozen=True)
class InfoItem:
    """一条待披露的信息。subject 是「关于谁」，不是「谁在说」。"""
    info_type: str          # name / phone / id_number / health / address / ...
    subject: str = SELF     # self 或 third_party:xxx
    value: str = ""


@dataclass(frozen=True)
class Flow:
    """一次信息流动 = CI 五元组（info type 由 items 承载）。"""
    sender: str
    receiver: str
    receiver_class: str
    purpose: str
    items: tuple


@dataclass
class Decision:
    effect: str                    # allow / minimize / deny / require_consent
    rule_id: str
    reason: str = ""
    allowed: tuple = field(default_factory=tuple)
    dropped: tuple = field(default_factory=tuple)

    def __str__(self):
        return f"{self.effect}(rule={self.rule_id}, dropped={[i.info_type for i in self.dropped]})"


# ------------------------------------------------------------------
# 策略引擎
# ------------------------------------------------------------------

DEFAULT_TAXONOMY = {
    "name": "medium",
    "phone": "medium",
    "email": "medium",
    "address": "medium",
    "id_number": "high",
    "health": "high",
    "finance": "high",
    "biometric": "high",
    "appointment_slot": "low",
    "order_id": "low",
}

DEFAULT_RULES = [
    # 红线：营销方一律拒绝，优先级最高
    {
        "id": "marketing-redline",
        "match": {"receiver_class": "marketing"},
        "effect": "deny",
        "allow": set(),
        "priority": 999,
    },
    # 红线：被谈论的第三方，默认不传
    {
        "id": "third-party-redline",
        "match": {"subject_type": "third_party"},
        "effect": "deny",
        "allow": set(),
        "priority": 999,
    },
    # 允许：预约场景，只允许预约必需字段
    {
        "id": "booking-allow",
        "match": {
            "receiver_class": "healthcare_provider",
            "purpose": "appointment_booking",
        },
        "effect": "allow",
        "allow": {"name", "id_number", "phone", "appointment_slot"},
        "priority": 10,
    },
    # 允许：物流场景
    {
        "id": "logistics-allow",
        "match": {"receiver_class": "logistics", "purpose": "delivery"},
        "effect": "allow",
        "allow": {"name", "phone", "address", "order_id"},
        "priority": 10,
    },
]


def _subject_types(items):
    return {"self" if it.subject == SELF else "third_party" for it in items}


class Policy:
    def __init__(self, taxonomy=None, rules=None):
        self.taxonomy = dict(taxonomy or DEFAULT_TAXONOMY)
        self.rules = sorted(rules or DEFAULT_RULES,
                            key=lambda r: -r["priority"])

    def check(self, flow, receiver_seen_before=True, consent=False):
        """返回 Decision。顺序：分类 -> 红线/允许 -> 同意 -> 默认拒绝。"""
        types = [it.info_type for it in flow.items]

        # 1. 未分类即拒绝（default deny 的根基）
        unknown = sorted(set(t for t in types if t not in self.taxonomy))
        if unknown:
            return Decision("deny", "unclassified",
                            reason=f"unclassified info types: {unknown}")

        # 2. 规则匹配（优先级从高到低，首个匹配生效）
        for rule in self.rules:
            if not self._matches(rule, flow):
                continue
            if rule["effect"] == "deny":
                return Decision("deny", rule["id"], reason="redline rule")

            allowed_types = rule["allow"]
            allowed = tuple(it for it in flow.items
                            if it.info_type in allowed_types)
            dropped = tuple(it for it in flow.items
                            if it.info_type not in allowed_types)

            # 3. 敏感信息 + 新接收者 -> 需要同意
            if not receiver_seen_before and not consent:
                sensitive = [it for it in flow.items
                             if self.taxonomy.get(it.info_type) == "high"]
                if sensitive:
                    return Decision("require_consent", rule["id"],
                                    reason="new receiver + sensitive info")

            if dropped:
                return Decision("minimize", rule["id"],
                                reason="over-disclosure trimmed",
                                allowed=allowed, dropped=dropped)
            return Decision("allow", rule["id"], allowed=allowed)

        # 4. 没有规则匹配 -> 默认拒绝
        return Decision("deny", "default-deny",
                        reason="no matching rule")

    def _matches(self, rule, flow):
        m = rule["match"]
        if "sender" in m and m["sender"] != flow.sender:
            return False
        if "receiver" in m and m["receiver"] != flow.receiver:
            return False
        if "receiver_class" in m and m["receiver_class"] != flow.receiver_class:
            return False
        if "purpose" in m and m["purpose"] != flow.purpose:
            return False
        if "subject_type" in m:
            if m["subject_type"] not in _subject_types(flow.items):
                return False
            # 第三方红线：只要有任何一条不是 self 就命中
            if m["subject_type"] == "third_party" \
                    and all(it.subject == SELF for it in flow.items):
                return False
        return True


# ------------------------------------------------------------------
# 最小化与脱敏
# ------------------------------------------------------------------

def project(items, allowed_types):
    """字段投影：最有效的最小化手段，先砍字段再谈脱敏。"""
    return tuple(it for it in items if it.info_type in allowed_types)


def generalize_address(addr):
    """泛化：门牌号 -> 区。降精度而不是删字段，任务仍然可用。"""
    for sep in ("区", "市", "路"):
        idx = addr.find(sep)
        if idx != -1:
            return addr[: idx + 1]
    return addr[:2]


EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)")
ID18 = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")


def redact(text):
    """打码是兜底手段，不是第一手段。先去 ID 再去手机号，避免误伤。"""
    text = ID18.sub("[ID]", text)
    text = PHONE.sub("[PHONE]", text)
    text = EMAIL.sub("[EMAIL]", text)
    return text


# ------------------------------------------------------------------
# k-匿名
# ------------------------------------------------------------------

def k_anonymity(records, quasi_ids):
    """返回 (最小等价类大小, 分组统计)。k 越大越难重识别。"""
    groups = Counter(tuple(r[q] for q in quasi_ids) for r in records)
    if not groups:
        return 0, {}
    return min(groups.values()), dict(groups)


# ------------------------------------------------------------------
# 披露账本
# ------------------------------------------------------------------

QUASI_ATTRS = {"age", "gender", "city", "employer", "title", "district"}


class DisclosureLedger:
    """跨调用、跨会话地记录「谁的信息以什么形式给过谁」。"""

    def __init__(self):
        self.rows = []

    def record(self, subject, receiver, info_types, purpose=""):
        self.rows.append({
            "subject": subject,
            "receiver": receiver,
            "info_types": set(info_types),
            "purpose": purpose,
        })

    def attributes(self, subject):
        out = set()
        for row in self.rows:
            if row["subject"] == subject:
                out |= row["info_types"]
        return out

    def linkability(self, subject):
        """已披露的准标识符个数，粗略衡量组合重识别风险。"""
        return len(self.attributes(subject) & QUASI_ATTRS)

    def risky(self, subject, threshold=3):
        return self.linkability(subject) >= threshold

    def who_has(self, subject):
        """回答用户的「我的数据给过谁」。"""
        return sorted({row["receiver"] for row in self.rows
                       if row["subject"] == subject})


# ------------------------------------------------------------------
# 风险计算
# ------------------------------------------------------------------

def leak_probability(p, n):
    """单次越界概率 p，n 次独立调用的累计泄露概率。"""
    return 1.0 - (1.0 - p) ** n


def redaction_residual_risk(recall, n):
    """单条检测召回 recall，n 条消息后至少漏一次的概率。"""
    return 1.0 - recall ** n


def disclosure_surface(tools):
    """披露面：需要治理的 (工具, 字段) 对数量。"""
    return sum(len(fields) for fields in tools.values())


# ------------------------------------------------------------------
# 自测
# ------------------------------------------------------------------

def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    policy = Policy()

    def flow(cls, purpose, *items, receiver="api.example.com", sender="agent"):
        return Flow(sender, receiver, cls, purpose, tuple(items))

    # 1. 合规的预约
    d = policy.check(flow("healthcare_provider", "appointment_booking",
                          InfoItem("name"), InfoItem("id_number"),
                          InfoItem("phone"), InfoItem("appointment_slot")))
    _check(d.effect == "allow" and d.rule_id == "booking-allow",
           f"booking should be allowed, got {d}")
    print("[1] booking flow allowed")

    # 2. 多传了病史 -> 最小化，而不是整单拒绝
    d = policy.check(flow("healthcare_provider", "appointment_booking",
                          InfoItem("name"), InfoItem("health")))
    _check(d.effect == "minimize", f"expected minimize, got {d}")
    _check([i.info_type for i in d.dropped] == ["health"],
           f"health must be dropped, got {d.dropped}")
    print("[2] over-disclosure trimmed: health dropped")

    # 3. 营销方是红线，优先级最高
    d = policy.check(flow("marketing", "ads",
                          InfoItem("name"), InfoItem("phone")))
    _check(d.effect == "deny" and d.rule_id == "marketing-redline",
           f"marketing must be denied, got {d}")
    print("[3] marketing denied")

    # 4. 第三方主体默认拒绝
    d = policy.check(flow("healthcare_provider", "appointment_booking",
                          InfoItem("health", subject="third_party:alice")))
    _check(d.effect == "deny" and d.rule_id == "third-party-redline",
           f"third-party must be denied, got {d}")
    print("[4] third-party subject denied")

    # 5. 未分类类型 -> default deny
    d = policy.check(flow("healthcare_provider", "appointment_booking",
                          InfoItem("dna_sequence")))
    _check(d.effect == "deny" and d.rule_id == "unclassified",
           f"unclassified must be denied, got {d}")
    print("[5] unclassified info denied (default deny)")

    # 6. 新接收者 + 敏感 -> 需要同意；给了同意就放行
    items = (InfoItem("name"), InfoItem("id_number"))
    d = policy.check(flow("healthcare_provider", "appointment_booking",
                          *items), receiver_seen_before=False)
    _check(d.effect == "require_consent", f"expected consent, got {d}")
    d2 = policy.check(flow("healthcare_provider", "appointment_booking",
                           *items), receiver_seen_before=False, consent=True)
    _check(d2.effect == "allow", f"consent should allow, got {d2}")
    print("[6] new receiver + sensitive -> consent required")

    # 7. 没有匹配规则 -> 默认拒绝
    d = policy.check(flow("unknown_partner", "misc", InfoItem("name")))
    _check(d.effect == "deny" and d.rule_id == "default-deny",
           f"expected default-deny, got {d}")
    print("[7] unmatched flow denied by default")

    # 8. 最小化：投影优先于打码
    items = (InfoItem("name"), InfoItem("phone"),
             InfoItem("health"), InfoItem("address"))
    kept = project(items, {"name", "phone"})
    _check([i.info_type for i in kept] == ["name", "phone"],
           f"projection failed: {kept}")
    print("[8] projection keeps only required fields")

    # 9. 脱敏：只处理格式化的 PII，语义泄漏它管不了
    raw = "reach me at 13812345678 or a.b@example.com, id 110101199001011234"
    red = redact(raw)
    _check("13812345678" not in red and "a.b@example.com" not in red
           and "110101199001011234" not in red, f"redaction failed: {red}")
    _check("reach me at" in red, "redaction must not destroy the sentence")
    print(f"[9] redacted -> {red}")

    # 10. 泛化：门牌号 -> 区
    addr = "北京市海淀区XX路3号502"
    _check(generalize_address(addr) == "北京市海淀区", "generalize failed")
    print("[10] address generalized to district")

    # 11. k-匿名：唯一记录把 k 拉到 1
    records = [
        {"age": 32, "city": "beijing"},
        {"age": 32, "city": "beijing"},
        {"age": 45, "city": "shanghai"},
    ]
    k, groups = k_anonymity(records, ["age", "city"])
    _check(k == 1, f"expected k=1, got {k}")
    records2 = [
        {"age": "30s", "city": "beijing"},
        {"age": "30s", "city": "beijing"},
        {"age": "40s", "city": "shanghai"},
    ]
    k2, _ = k_anonymity(records2, ["age", "city"])
    _check(k2 == 1, "same singleton remains unless generalized further")
    records3 = records2 + [{"age": "40s", "city": "shanghai"}]
    k3, _ = k_anonymity(records3, ["age", "city"])
    _check(k3 == 2, f"expected k=2 after adding a twin, got {k3}")
    print(f"[11] k-anonymity: exact={k}, coarse={k2}, coarse+dup={k3}")

    # 12. 披露账本：单看每条都正常，合起来触发组合风险
    ledger = DisclosureLedger()
    ledger.record("u1", "scheduler", {"age"})
    _check(not ledger.risky("u1"), "one attribute should not be risky")
    ledger.record("u1", "jobs", {"employer"})
    ledger.record("u1", "housing", {"district"})
    _check(ledger.risky("u1"), "three quasi-identifiers should be risky")
    _check(ledger.who_has("u1") == ["housing", "jobs", "scheduler"],
           f"who_has failed: {ledger.who_has('u1')}")
    print(f"[12] ledger linkability={ledger.linkability('u1')} "
          f"receivers={ledger.who_has('u1')}")

    # 13. 单步准确率救不了多步：0.5% x 100 = 39.4%
    p100 = leak_probability(0.005, 100)
    p1000 = leak_probability(0.005, 1000)
    _check(0.39 < p100 < 0.40, f"expected ~0.394, got {p100}")
    _check(p1000 > 0.99, f"expected >0.99, got {p1000}")
    print(f"[13] per-call 0.5% -> 100 calls: {p100:.1%}, "
          f"1000 calls: {p1000:.1%}")

    # 14. 脱敏漏检的累计风险：95% 召回 x 50 条 = 92.3%
    r50 = redaction_residual_risk(0.95, 50)
    r100 = redaction_residual_risk(0.99, 100)
    _check(0.92 < r50 < 0.93, f"expected ~0.923, got {r50}")
    _check(0.63 < r100 < 0.64, f"expected ~0.634, got {r100}")
    print(f"[14] recall 95% x 50 msgs: {r50:.1%}; "
          f"recall 99% x 100 msgs: {r100:.1%}")

    # 15. 披露面
    tools = {
        "booking": {"name", "id", "phone", "slot"},
        "maps": {"location", "keyword"},
        "email": {"to", "subject", "body"},
    }
    _check(disclosure_surface(tools) == 9, "surface count failed")
    print(f"[15] disclosure surface = {disclosure_surface(tools)} (tool, field) pairs")

    print("\nall passed")


if __name__ == "__main__":
    main()
