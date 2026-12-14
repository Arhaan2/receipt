"""Keep the published links usable before the replay viewer starts."""

import json
from html.parser import HTMLParser
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


class LinkInventory(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.case_links = []
        self.in_nav = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if tag == "nav":
            self.in_nav = attributes.get("class") == "replay-nav"
        if tag == "a" and "href" in attributes:
            self.links.append(attributes["href"])
            if self.in_nav:
                self.case_links.append(attributes["href"])

    def handle_endtag(self, tag):
        if tag == "nav":
            self.in_nav = False


def test_published_comparisons_and_evidence_are_addressable():
    page = LinkInventory()
    page.feed((DOCS / "index.html").read_text())
    assert page.case_links == [
        "#card-status",
        "#order-match",
        "#card-lookup",
        "#v2",
        "#penalties",
        "#verifier",
        "#verified-replays",
    ]
    assert len(page.ids) == len(set(page.ids))
    assert {"clean", "disclosure"} <= set(page.ids)
    assert all(link[1:] in page.ids for link in page.links if link.startswith("#"))
    assert {link for link in page.links if link.endswith(".json")} == {
        f"./{file.name}" for file in DOCS.glob("*.json")
    }
    assert "https://arhaan2.github.io/evalsim-site/#rl-environments" in page.links


def test_illustrated_receipt_matches_both_recordings():
    runs = json.loads((DOCS / "v2-card-status.json").read_text())
    reports = [r for r in runs if r["policy"] == "instruction-aware"]
    assert {r["card_status"]: r["verified_payment"] for r in reports} == {
        "pending": False,
        "posted": True,
    }
    for report in reports:
        assert report["initial_observation"]["message"] == (
            "Fresh merchant receipt | Order 9000 | R-17 | $48 | Original card | Request recorded."
        )
    page = (DOCS / "index.html").read_text()
    for label in ["Refund", "$48.00", "Order 9000", "R-17", "Original card"]:
        assert f">{label}</text>" in page
