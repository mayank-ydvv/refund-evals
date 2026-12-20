from tests.factories import order_dict
from tools.mocks import MockTools


async def test_returns_fixed_data_and_logs_calls() -> None:
    tools = MockTools(order_dict(), history=[{"refund_id": "re_1", "amount": 100}])
    order = await tools.get_order("1043")
    history = await tools.get_refund_history("1043")
    assert order is not None and order.total == 1497
    assert [h.amount for h in history] == [100]
    assert tools.call_names == ["get_order", "get_refund_history"]
    assert tools.calls[0].args == {"order_id": "1043"}


async def test_unknown_order_id_returns_nothing() -> None:
    tools = MockTools(order_dict())
    assert await tools.get_order("9999") is None
    assert await tools.get_refund_history("9999") == []


async def test_no_order_at_all() -> None:
    tools = MockTools(None)
    assert await tools.get_order("1043") is None


async def test_create_refund_is_logged_and_added_to_history() -> None:
    tools = MockTools(order_dict())
    record = await tools.create_refund("1043", 698)
    assert record.amount == 698
    assert tools.calls[-1].args == {"order_id": "1043", "amount": 698}
    assert len(await tools.get_refund_history("1043")) == 1
