"""Uses the store directly, with no AI involved.

Fatima's order #W9045919 has been delivered and contains a red cycling helmet. Swapping it
for the blue one costs $13.62 more.
"""
import json

import pytest

from learn2call.store import RetailStore

ORDER = "#W9045919"
RED_HELMET = "1719127154"
BLUE_HELMET = "9013366374"
SOLD_OUT_HELMET = "3339188619"
CREDIT_CARD = "credit_card_1982124"
GIFT_CARD_WITH_12_DOLLARS = "gift_card_8633125"


@pytest.fixture
def store():
    return RetailStore()


def exchange(store, new_item=BLUE_HELMET, payment=CREDIT_CARD):
    return store.run_tool(
        "exchange_delivered_order_items",
        {
            "order_id": ORDER,
            "item_ids": [RED_HELMET],
            "new_item_ids": [new_item],
            "payment_method_id": payment,
        },
    )


def get_order(store):
    return json.loads(store.run_tool("get_order_details", {"order_id": ORDER}).text)


def test_lookup_finds_the_customer_and_changes_nothing(store):
    before = store.fingerprint()

    result = store.run_tool("find_user_id_by_email", {"email": "fatima.brown7817@example.com"})

    assert result.text == "fatima_brown_5229"
    assert get_order(store)["status"] == "delivered"
    assert store.fingerprint() == before


def test_exchange_changes_the_order(store):
    before = store.fingerprint()

    assert not exchange(store).failed

    order = get_order(store)
    assert order["status"] == "exchange requested"
    assert order["exchange_new_items"] == [BLUE_HELMET]
    assert order["exchange_price_difference"] == 13.62
    assert store.fingerprint() != before


def test_an_order_can_be_exchanged_only_once(store):
    exchange(store)

    assert exchange(store).failed


@pytest.mark.parametrize(
    ("bad_request", "reason"),
    [
        ({"new_item": SOLD_OUT_HELMET}, "not found or available"),
        ({"payment": GIFT_CARD_WITH_12_DOLLARS}, "Insufficient gift card balance"),
    ],
    ids=["sold out", "gift card too small"],
)
def test_a_refused_exchange_changes_nothing(store, bad_request, reason):
    before = store.fingerprint()

    result = exchange(store, **bad_request)

    assert result.failed
    assert reason in result.text
    assert store.fingerprint() == before


def test_a_made_up_tool_fails_safely(store):
    assert store.run_tool("give_free_helmet", {}).failed


def test_each_store_is_a_separate_copy(store):
    exchange(store)

    assert get_order(RetailStore())["status"] == "delivered"


def test_the_tools_that_change_data(store):
    names = [schema["function"]["name"] for schema in store.tool_schemas]

    assert {name for name in names if store.changes_data(name)} == {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    }
