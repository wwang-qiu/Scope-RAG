"""显式的跨品类来源规则；空品类本身不代表通用政策。"""

# 已核对该来源为第三方商家的七天无理由通用规则；每条正文中的商品条件仍需保留。
# 此规则不批准材料入库，不解除冲突限制，也不扩展至自营或混合范围来源。
GENERAL_CATEGORY_SOURCES = {"jd_third_party_seven_days": "third_party"}


# 功能：只对已明确登记的跨品类来源放行，其他空品类仍视为范围未知。
def scope_matches(chunk, seller_type, category):
    scope = chunk["scope"]
    if scope.get("seller_type") != seller_type:
        return False
    if scope.get("product_category") == category:
        return True
    return (
        scope.get("product_category") is None
        and GENERAL_CATEGORY_SOURCES.get(chunk.get("source_id")) == seller_type
    )
