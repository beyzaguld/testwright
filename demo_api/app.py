"""ShopAPI: a small demo backend that Testwright writes tests for.

The OpenAPI contract lives in openapi.yaml. Planted bugs ("mutants") can be
switched on per instance so the evaluation can check whether generated tests
catch real product bugs. See BUGS.md for the list.
"""
from __future__ import annotations

import copy
from datetime import date

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

USERS = {
    "alice": {"password": "alice-pass", "role": "customer"},
    "bob": {"password": "bob-pass", "role": "customer"},
    "admin": {"password": "admin-pass", "role": "admin"},
}

SEED_PRODUCTS = {
    1: {"id": 1, "name": "Coffee beans", "price": 12.5, "stock": 100},
    2: {"id": 2, "name": "French press", "price": 30.0, "stock": 20},
    3: {"id": 3, "name": "Grinder", "price": 80.0, "stock": 5},
}

SEED_DISCOUNTS = {
    "WELCOME10": {"code": "WELCOME10", "percent": 10, "expires_at": "2026-12-31"},
    "OLD20": {"code": "OLD20", "percent": 20, "expires_at": "2026-01-31"},
}

# Orders that exist before any test runs (bob's shipped order is used by cancel tests).
SEED_ORDERS = {
    100: {"id": 100, "owner": "bob", "items": [{"product_id": 1, "quantity": 1}],
          "total": 12.5, "status": "shipped", "discount_code": None},
}

ALL_BUGS = {
    "B1_EXPIRED_DISCOUNT_ACCEPTED",
    "B2_QUANTITY_LIMIT_MISSING",
    "B3_ORDER_VISIBLE_TO_OTHERS",
    "B4_CANCEL_SHIPPED_ALLOWED",
    "B5_EMPTY_CART_500",
    "B6_DISCOUNT_APPLIED_TWICE",
    "B7_CUSTOMER_CAN_CREATE_PRODUCT",
    "B8_UNKNOWN_PRODUCT_200",
    "B9_MAX_PRICE_EXCLUSIVE",
    "B10_BAD_LOGIN_400",
    "B11_CANCELLED_LISTED_AS_ACTIVE",
}


def _err(status: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": detail})


def create_app(bugs: set[str] | None = None, today: date = date(2026, 11, 22)) -> FastAPI:
    """Build a fresh app with its own in-memory data. Every call is an isolated sandbox."""
    bugs = set(bugs or ())
    unknown = bugs - ALL_BUGS
    if unknown:
        raise ValueError(f"unknown bugs: {sorted(unknown)}")

    app = FastAPI(title="ShopAPI", version="1.4.0")
    db = {
        "products": copy.deepcopy(SEED_PRODUCTS),
        "discounts": copy.deepcopy(SEED_DISCOUNTS),
        "orders": copy.deepcopy(SEED_ORDERS),
        "carts": {u: {} for u in USERS},
        "tokens": {},
        "next_order": 101,
        "next_product": 4,
    }

    def current_user(authorization: str | None) -> str | None:
        if not authorization or not authorization.startswith("Bearer "):
            return None
        return db["tokens"].get(authorization.removeprefix("Bearer "))

    async def body(request: Request) -> dict:
        try:
            data = await request.json()
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    @app.post("/auth/login")
    async def login(request: Request):
        data = await body(request)
        user = USERS.get(data.get("username"))
        if not user or user["password"] != data.get("password"):
            return _err(400 if "B10_BAD_LOGIN_400" in bugs else 401, "invalid credentials")
        token = f"tok-{data['username']}-{len(db['tokens']) + 1}"
        db["tokens"][token] = data["username"]
        return {"token": token, "role": user["role"]}

    @app.get("/products")
    async def list_products(max_price: float | None = None):
        items = list(db["products"].values())
        if max_price is not None:
            if "B9_MAX_PRICE_EXCLUSIVE" in bugs:
                items = [p for p in items if p["price"] < max_price]
            else:
                items = [p for p in items if p["price"] <= max_price]
        return {"items": items}

    @app.get("/products/{product_id}")
    async def get_product(product_id: int):
        product = db["products"].get(product_id)
        if product is None:
            if "B8_UNKNOWN_PRODUCT_200" in bugs:
                return JSONResponse(status_code=200, content=None)
            return _err(404, "product not found")
        return product

    @app.post("/products")
    async def create_product(request: Request, authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        if USERS[user]["role"] != "admin" and "B7_CUSTOMER_CAN_CREATE_PRODUCT" not in bugs:
            return _err(403, "admin role required")
        data = await body(request)
        if not isinstance(data.get("name"), str) or not data["name"]:
            return _err(422, "name is required")
        price = data.get("price")
        if not isinstance(price, (int, float)) or price <= 0:
            return _err(422, "price must be a positive number")
        pid = db["next_product"]
        db["next_product"] += 1
        product = {"id": pid, "name": data["name"], "price": float(price), "stock": int(data.get("stock", 0))}
        db["products"][pid] = product
        return JSONResponse(status_code=201, content=product)

    @app.get("/cart")
    async def get_cart(authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        cart = db["carts"][user]
        items = [{"product_id": pid, "quantity": q} for pid, q in cart.items()]
        return {"items": items}

    @app.post("/cart/items")
    async def add_to_cart(request: Request, authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        data = await body(request)
        pid, qty = data.get("product_id"), data.get("quantity")
        if not isinstance(pid, int) or not isinstance(qty, int):
            return _err(422, "product_id and quantity must be integers")
        if pid not in db["products"]:
            return _err(404, "product not found")
        limit_ok = qty >= 1 and (qty <= 10 or "B2_QUANTITY_LIMIT_MISSING" in bugs)
        if not limit_ok:
            return _err(422, "quantity must be between 1 and 10")
        db["carts"][user][pid] = qty
        return JSONResponse(status_code=201, content={"product_id": pid, "quantity": qty})

    @app.post("/orders")
    async def place_order(request: Request, authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        data = await body(request)
        cart = db["carts"][user]
        if not cart:
            if "B5_EMPTY_CART_500" in bugs:
                return _err(500, "internal server error")
            return _err(400, "cart is empty")
        subtotal = sum(db["products"][pid]["price"] * q for pid, q in cart.items())
        code = data.get("discount_code")
        total = subtotal
        if code is not None:
            disc = db["discounts"].get(code)
            if disc is None:
                return _err(404, "discount code not found")
            expired = date.fromisoformat(disc["expires_at"]) < today
            if expired and "B1_EXPIRED_DISCOUNT_ACCEPTED" not in bugs:
                return _err(400, "discount expired")
            factor = 1 - disc["percent"] / 100
            total = subtotal * factor * (factor if "B6_DISCOUNT_APPLIED_TWICE" in bugs else 1)
        oid = db["next_order"]
        db["next_order"] += 1
        order = {"id": oid, "owner": user, "items": [{"product_id": p, "quantity": q} for p, q in cart.items()],
                 "total": round(total, 2), "status": "placed", "discount_code": code}
        db["orders"][oid] = order
        db["carts"][user] = {}
        return JSONResponse(status_code=201, content=_public(order))

    @app.get("/orders")
    async def list_orders(status: str | None = None, authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        mine = [o for o in db["orders"].values() if o["owner"] == user]
        if status == "active":
            hidden = set() if "B11_CANCELLED_LISTED_AS_ACTIVE" in bugs else {"cancelled"}
            mine = [o for o in mine if o["status"] not in hidden]
        return {"items": [_public(o) for o in mine]}

    @app.get("/orders/{order_id}")
    async def get_order(order_id: int, authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        order = db["orders"].get(order_id)
        if order is None:
            return _err(404, "order not found")
        allowed = order["owner"] == user or USERS[user]["role"] == "admin"
        if not allowed and "B3_ORDER_VISIBLE_TO_OTHERS" not in bugs:
            return _err(403, "not allowed to view this order")
        return _public(order)

    @app.post("/orders/{order_id}/cancel")
    async def cancel_order(order_id: int, authorization: str | None = Header(None)):
        user = current_user(authorization)
        if user is None:
            return _err(401, "authentication required")
        order = db["orders"].get(order_id)
        if order is None:
            return _err(404, "order not found")
        if order["owner"] != user and USERS[user]["role"] != "admin":
            return _err(403, "not allowed to cancel this order")
        if order["status"] == "shipped" and "B4_CANCEL_SHIPPED_ALLOWED" not in bugs:
            return _err(409, "shipped orders cannot be cancelled")
        if order["status"] == "cancelled":
            return _err(409, "order already cancelled")
        order["status"] = "cancelled"
        return _public(order)

    return app


def _public(order: dict) -> dict:
    return {k: order[k] for k in ("id", "items", "total", "status", "discount_code")}
