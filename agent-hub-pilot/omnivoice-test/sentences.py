"""The three test sentences shared by the OmniVoice and Kokoro benchmarks."""

SENTENCES = {
    "en": "Good morning! Your build finished successfully, and three new tasks are waiting in the review queue.",
    "zh": "下午的会议改到明天上午，请提前准备好项目进度报告。",
    "mix": "我刚把 pull request 提交到 GitHub 了，你有空的时候帮我 review 一下。",
}

REF = {
    "en": ("ref/en.wav", "Hi there. I'm your assistant, and I'll read your messages out loud whenever you need me."),
    "zh": ("ref/zh.wav", "你好，我是你的语音助手，有什么需要随时告诉我。"),
}
