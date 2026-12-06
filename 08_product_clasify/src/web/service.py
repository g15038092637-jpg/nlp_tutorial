class TitlePredict:
    def __init__(self, predictor):
        self.predictor = predictor

    def predict(self, text: str | list[str]) -> str | list[str]:
        return self.predictor.predict(text)
