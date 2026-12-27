class Fault(ValueError):
    """Stable public error. Never include a path, signer identity or caption."""

    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code

    def status(self):
        return {"error": self.code, "detail": str(self)}


def require(valid, code, detail):
    if not valid:
        raise Fault(code, detail)
