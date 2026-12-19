"""Inventory use cases, independent of HTTP and Streamlit."""

from app import database


def list_expected():
    return database.list_inventory()


def replace_expected(items):
    return database.replace_inventory(items)


def replace_observed(items):
    return database.replace_observations(items)


def save_vision_observations(items):
    return database.upsert_vision_observations(items)


def compare_expected_to_observed():
    return database.inventory_comparison()
