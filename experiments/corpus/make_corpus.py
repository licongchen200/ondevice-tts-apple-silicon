"""Builds corpus.jsonl: original voice-assistant prompts written for this study (no third-party text).

Categories: short (<= 8 words / <= 12 characters), medium, long (>= 25 words / >= 40 characters), and
hard (numbers, dates, times, currency, abbreviations, URLs) that stress text normalisation.
Run: python3 -I make_corpus.py
"""
import json
from pathlib import Path

EN = {
    "short": [
        "Sure, I can help with that.",
        "Your timer is done.",
        "I didn't catch that, sorry.",
        "Calling Mom now.",
        "The door is locked.",
        "Okay, playing some jazz.",
        "Good night, sleep well.",
    ],
    "medium": [
        "Good morning! Your build finished successfully, and three new tasks are waiting in the review queue.",
        "It looks like rain this afternoon, so you might want to bring an umbrella.",
        "I've moved your dentist appointment to Thursday and sent a note to the office.",
        "The quarterly report is ready, but two charts still need their captions.",
        "Your package was delivered to the front porch about ten minutes ago.",
        "I found four restaurants nearby that are still open and take reservations.",
        "Battery is running low, so I've turned on power saving mode for you.",
        "Do you want me to read the summary now, or save it for later?",
    ],
    "long": [
        "While you were in the meeting, the deployment pipeline failed on the integration tests, so I paused the release and opened a ticket with the full error log attached for the platform team.",
        "Here is your afternoon: a design review at two, a quick call with the recruiting team at three thirty, and then nothing else until the dinner reservation you made for seven.",
        "I compared the three apartment listings you saved, and the one near the park has the lowest rent, the shortest commute, and a landlord who answered within an hour.",
        "The translation is done, but a few legal terms in the second section are ambiguous, so I'd recommend asking a native speaker to check them before you send the contract.",
        "Traffic on the highway is heavy because of an accident near the bridge, so leaving now would get you there about twenty minutes late unless you take the river road instead.",
        "Your daughter's school sent a reminder that the science fair projects are due next Friday, and parents are welcome to attend the exhibition in the gym that evening.",
        "I can summarise the article in three sentences, translate it into Chinese, or draft a short reply to the author; just tell me which one you'd prefer.",
    ],
    "hard": [
        "Your flight UA 857 departs at 6:45 a.m. on March 3rd from gate B12.",
        "The total comes to $1,249.99, including 8.5% sales tax.",
        "Please visit docs.example.com/v2/setup for the API key instructions.",
        "Dr. Smith's office is at 221B Baker St., Suite 4, and opens at 9.",
        "The CPU temperature reached 92°C, and RAM usage is at 87%.",
        "NASA and the ESA will livestream the launch on 12/14/2026 at 14:30 UTC.",
        "Call me at 555-0142, extension 3, before 5 p.m. PST.",
        "Version 3.12.1 fixed 47 bugs and improved startup time by 2.5x.",
    ],
}

ZH = {
    "short": [
        "好的，马上处理。",
        "闹钟已经关掉了。",
        "抱歉，我没听清楚。",
        "正在给妈妈打电话。",
        "门已经锁好了。",
        "晚安，祝你好梦。",
        "收到，我记下了。",
    ],
    "medium": [
        "下午的会议改到明天上午，请提前准备好项目进度报告。",
        "今天下午可能会下雨，出门的时候记得带上雨伞。",
        "我已经把牙医的预约改到周四，并通知了诊所。",
        "季度报告已经准备好了，不过还有两张图表缺少说明文字。",
        "你的快递十分钟前已经送到家门口了。",
        "附近有四家餐厅还在营业，而且都可以预约座位。",
        "电量有点低，我已经帮你打开了省电模式。",
        "你想现在听摘要，还是先保存起来稍后再听？",
    ],
    "long": [
        "你开会的时候，部署流程在集成测试阶段失败了，所以我暂停了发布，并且给平台团队提交了一个附带完整错误日志的工单。",
        "下午的安排是这样的：两点有一个设计评审，三点半和招聘团队简单通个电话，之后一直到晚上七点的晚餐预约之前都没有别的事情。",
        "我比较了你收藏的三套公寓，靠近公园的那一套租金最低、通勤时间最短，而且房东一个小时之内就回复了消息。",
        "翻译已经完成了，但是第二部分有几个法律术语含义不太明确，建议你在发送合同之前请母语人士再检查一遍。",
        "高速公路上因为桥附近发生了事故，现在非常拥堵，如果现在出发大概会迟到二十分钟，除非你改走沿河的那条路。",
        "孩子的学校发来提醒，科学展览的作品需要在下周五之前提交，当天晚上欢迎家长到体育馆参观展览。",
        "我可以用三句话总结这篇文章，把它翻译成英文，或者帮你给作者起草一封简短的回信，你看需要哪一种？",
    ],
    "hard": [
        "你的航班将于3月3日早上6:45从B12登机口起飞。",
        "总金额是1249.99元，其中包含8.5%的税费。",
        "会议定在2026年12月14日下午2点30分开始。",
        "CPU温度达到了92°C，内存占用率是87%。",
        "请拨打400-820-8820，然后按3转人工服务。",
        "新版本3.12.1修复了47个问题，启动速度提升了2.5倍。",
        "今天的气温是零下5度到12度，空气质量指数为135。",
        "这份文件一共有268页，第1到第35页是附录。",
    ],
}

MIX = [
    "我刚把 pull request 提交到 GitHub 了，你有空的时候帮我 review 一下。",
    "明天早上的 stand-up meeting 改到十点了。",
    "这个 bug 只在 Safari 浏览器里出现，Chrome 上没有问题。",
    "我已经把 PPT 发到你的邮箱了，记得在 deadline 之前确认。",
    "你的 iPhone 电量只剩百分之十五了，要不要打开低电量模式？",
    "今天的 keynote 里，Apple 发布了新的 MacBook Pro。",
    "请把 API key 放在环境变量里，不要直接写进 code 里面。",
    "Docker container 已经重启了，服务现在恢复正常。",
    "这周的 sprint 还剩三个 ticket 没有完成。",
    "帮我在 Google Calendar 上加一个 reminder，下午三点开会。",
    "我们用的是 Python 3.12，还有 PyTorch 2.8。",
    "这个 feature 下周一 release，QA 团队正在做最后的 testing。",
    "Okay, 我已经把你的 playlist 换成 lo-fi 音乐了。",
    "你的 Uber 司机还有两分钟到，车牌是一辆白色的 Tesla。",
    "我觉得这个 design 很 clean，但是 font size 有点小。",
    "下载完成了，文件保存在 Downloads 文件夹里。",
    "这个 project 的 repo 在 GitLab 上，branch 叫 feature-login。",
    "Zoom 会议的链接我已经发到群里了。",
    "今天 Bitcoin 的价格涨了百分之三。",
    "记得把 Wi-Fi 密码告诉新来的同事。",
]


def main():
    rows = []
    for lang, table in (("en", EN), ("zh", ZH)):
        for cat, items in table.items():
            for i, t in enumerate(items, 1):
                rows.append({"id": f"{lang}-{cat}-{i:02d}", "lang": lang, "cat": cat, "text": t})
    rows += [{"id": f"mix-{i:02d}", "lang": "mix", "cat": "mix", "text": t} for i, t in enumerate(MIX, 1)]
    out = Path(__file__).with_name("corpus.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    from collections import Counter
    print(len(rows), Counter((r["lang"], r["cat"]) for r in rows))


if __name__ == "__main__":
    main()
