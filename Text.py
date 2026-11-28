class douwu:
    def say(self):
        print("会喵喵叫~")
class dog(douwu):
    def say(self):
        print(
            "会狗叫"
        )
class mao(douwu):
    def say(self):
        print(
            "喵喵喵"
        )
def jiao(who):
    who.say()
print("dog")
jiao(dog())
print("mao")
jiao(mao())


