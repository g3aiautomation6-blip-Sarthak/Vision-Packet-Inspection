"""Frozen 12-class mapping of the YOLOv8n V2 detector and the packet list of each product. Do not change the ids.

A product defines which packets (P1..Pn) must be present in the box and which detector class each packet is.
Packets may arrive in any order; the order here is only the display order.
"""
CLASS_NAMES = [
    "P1_36KW",      # 0
    "P1_54_10KW",   # 1
    "P2_36_54KW",   # 2
    "P2_10KW",      # 3
    "P3_36_54KW",   # 4
    "P3_10KW",      # 5
    "P4_36KW",      # 6
    "P4_54_10KW",   # 7
    "P5_SHARED",    # 8
    "P6_SHARED",    # 9
    "P7_54_10KW",   # 10
    "P8_10KW",      # 11
]
NUM_CLASSES = len(CLASS_NAMES)

# packet -> class name, per product (the P-number is what the operator sees)
PRODUCTS = {
    "3.6kW": {"P1": "P1_36KW", "P2": "P2_36_54KW", "P3": "P3_36_54KW", "P4": "P4_36KW", "P5": "P5_SHARED",
              "P6": "P6_SHARED"},
    "5.4kW": {"P1": "P1_54_10KW", "P2": "P2_36_54KW", "P3": "P3_36_54KW", "P4": "P4_54_10KW", "P5": "P5_SHARED",
              "P6": "P6_SHARED", "P7": "P7_54_10KW"},
    "10kW": {"P1": "P1_54_10KW", "P2": "P2_10KW", "P3": "P3_10KW", "P4": "P4_54_10KW", "P5": "P5_SHARED",
             "P6": "P6_SHARED", "P7": "P7_54_10KW", "P8": "P8_10KW"},
}
PRODUCT_LABELS = {"3.6kW": "3.6 kW", "5.4kW": "5.4 kW", "10kW": "10 kW"}


def validate_product(product):
    if product not in PRODUCTS:
        raise ValueError(f"unknown product {product!r}; choose one of {list(PRODUCTS)}")
    return product


def product_classes(product):
    """Required detector classes of a product, in packet order P1..Pn."""
    return list(PRODUCTS[validate_product(product)].values())


def packet_label(class_name):
    """'P3_36_54KW' -> 'P3' (the packet number shown to the operator)."""
    return str(class_name).split("_")[0]


def packets_text(class_names):
    """Operator text for a list of classes: 'P3, P5'."""
    return ", ".join(packet_label(c) for c in class_names)
