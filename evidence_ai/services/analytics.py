class AnalyticsService:
    def __init__(self, database) -> None:
        self.database = database

    def snapshot(self):
        return self.database.analytics()

