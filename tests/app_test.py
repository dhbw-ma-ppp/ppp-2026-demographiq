import pytest
import app as app_module


# Fixture um URLs aufzurufen, ohne echten Server zu starten.
@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as client:
        yield client


def test_homepage_loads(client):
    response = client.get("/")  # Startseite aufrufen
    assert response.status_code == 200  # Anfrage erfolgreich
    assert b"2025" in response.data  # Jahr 2025 im HTML Code


def test_population_without_year(client):
    response = client.get("/population")  # Ruft Populationsseite auf
    assert response.status_code == 200
    assert b"0" in response.data


def test_population_prediction(client, monkeypatch):
    class FakeModel:  # Ersatzmodell
        def predict(self, data):
            return [85000000]

    monkeypatch.setattr(app_module, "modelpop", FakeModel())  # führt Ersatzmodell aus
    response = client.get("/population?year=2030")  # Anfrage
    assert response.status_code == 200
    assert b"2030" in response.data
    assert b"85000000" in response.data


def test_demographics_prediction(client, monkeypatch):
    class FakeModel:
        def predict(self, data):
            return [[18.5, 58.2, 23.3]]

    monkeypatch.setattr(app_module, "modeldem", FakeModel())
    response = client.get("/demographics?year=2030")
    assert response.status_code == 200
    assert b"2030" in response.data
    assert b"18.5" in response.data
    assert b"58.2" in response.data
    assert b"23.3" in response.data
