"""Check share conservation in an action-free long-only replay order log."""

from research.calendar_evidence import _day, _name


def validate_flat_inventory(orders, lots, *, quantity_actions_absent):
    """Require an initially flat, complete log with no position changes outside orders.

    This optional check uses caller-declared assumptions. It does not establish
    corporate-action coverage or authenticate fills.
    """
    if quantity_actions_absent is not True:
        raise ValueError("Explicit absence of quantity-changing actions required")
    if type(orders) is not list or type(lots) is not dict:
        raise ValueError("Complete order list and instrument lots required")
    for symbol, lot in lots.items():
        _name(symbol)
        if type(lot) is not int or lot < 1:
            raise ValueError("Positive whole lot required")

    inventory = {}
    last_day = None
    for order in orders:
        day = _day(order["date"])
        if last_day is not None and day < last_day:
            raise ValueError("Orders must be chronological")
        last_day = day
        symbol = _name(order["symbol"])
        units = order["units"]
        if symbol not in lots or type(units) is not int or units < 1 or units % lots[symbol]:
            raise ValueError("Order must use known whole lots")
        side = order["side"]
        if side not in ("buy", "sell"):
            raise ValueError("Invalid order side")
        held = inventory.get(symbol, 0) + (units if side == "buy" else -units)
        if held < 0:
            raise ValueError(f"Oversell on {day} for {symbol}")
        inventory[symbol] = held
    if any(inventory.values()):
        raise ValueError("Replay ends with open inventory")
