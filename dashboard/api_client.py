import requests

class TrustConnectAPI:
    def __init__(self, base_url, token=None):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _request(self, method, path, **kwargs):
        headers = kwargs.pop("headers", {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        response = requests.request(
            method, f"{self.base_url}{path}", headers=headers, timeout=15, **kwargs
        )
        try:
            payload = response.json()
        except ValueError:
            payload = {"message": response.text or "Unexpected server response"}
        if not response.ok:
            error = RuntimeError(payload.get("message", f"HTTP {response.status_code}"))
            error.status_code = response.status_code
            raise error
        return payload

    def login(self, email, password):
        return self._request("POST", "/auth/login",
                             json={"email": email, "password": password})

    def get(self, path, headers=None):
        return self._request("GET", path, headers=headers or {})

    def patch(self, path):
        return self._request("PATCH", path)

    def post(self, path, json=None):
        return self._request("POST", path, json=json)

