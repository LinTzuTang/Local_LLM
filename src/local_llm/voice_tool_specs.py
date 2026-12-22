"""The tools the cascade voice assistant (voice_agent) can call, in Ollama's function format."""

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "查詢某個地點現在的天氣，以及今天、明天的氣溫與降雨機率（Open-Meteo）。"
                "只有在知道使用者在哪裡時才呼叫；不知道地點就先問使用者。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "地名，用使用者說的中文名稱，例如「內湖」「台北市信義區」",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_places",
            "description": (
                "用 OpenStreetMap 找某個地點附近約 1.5 公里內的店家（早午餐、咖啡、餐廳等），"
                "回傳店名、距離、營業時間與地址。"
                "使用者說「這附近」時，location 用使用者目前的位置。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "地名，例如「內湖」"},
                    "query": {
                        "type": "string",
                        "description": "要找的店家類型，例如「早午餐」「咖啡」「拉麵」",
                    },
                },
                "required": ["location", "query"],
            },
        },
    },
]
TOOL_NAMES = tuple(t["function"]["name"] for t in TOOL_SPECS)
