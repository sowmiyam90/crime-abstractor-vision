from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.core.window import Window
from kivy.uix.screenmanager import ScreenManager, Screen, SlideTransition
from kivy.uix.scrollview import ScrollView
from kivy.uix.widget import Widget
import os
from twilio.rest import Client

Window.size = (360, 640)

class LoginScreen(Screen):
    def __init__(self, **kwargs):
        super(LoginScreen, self).__init__(**kwargs)
        self.build_ui()

    def build_ui(self):
        layout = BoxLayout(orientation='vertical', padding=20, spacing=20)
        layout.bind(minimum_height=layout.setter('height'))

        header = Label(
            text="Login",
            font_size=32,
            color=(0.2, 0.4, 0.6, 1),
            size_hint=(1, None),
            height=50,
            bold=True,
            underline=True
        )
        layout.add_widget(header)

        layout.add_widget(Widget(size_hint=(1, 0.2)))  

        username_label = Label(
            text="Username:",
            color=(0, 0, 0, 1),
            size_hint=(1, None),
            height=30,
            font_size=16
        )
        layout.add_widget(username_label)

        self.username_input = TextInput(
            hint_text="Username",
            multiline=False,
            size_hint=(1, None),
            height=40,
            background_color=(1, 1, 1, 1),
            foreground_color=(0, 0, 0, 1),
            font_size=14,
            padding=[10, 10, 10, 10],
            cursor_color=(0, 0, 0, 1)
        )
        layout.add_widget(self.username_input)

        password_label = Label(
            text="Password:",
            color=(0, 0, 0, 1),
            size_hint=(1, None),
            height=30,
            font_size=16
        )
        layout.add_widget(password_label)

        self.password_input = TextInput(
            hint_text="Password",
            password=True,
            multiline=False,
            size_hint=(1, None),
            height=40,
            background_color=(1, 1, 1, 1),
            foreground_color=(0, 0, 0, 1),
            font_size=14,
            padding=[10, 10, 10, 10],
            cursor_color=(0, 0, 0, 1)
        )
        layout.add_widget(self.password_input)

        layout.add_widget(Widget(size_hint=(1, 0.2))) 

        self.login_button = Button(
            text="Login",
            size_hint=(None, None),
            size=(150, 40),
            background_normal='',
            background_color=(0, 0.5, 1, 1),
            color=(1, 1, 1, 1),
            font_size=16,
            pos_hint={'center_x': 0.5},
            bold=True
        )
        self.login_button.bind(on_press=self.verify_credentials)
        layout.add_widget(self.login_button)

        self.status_label = Label(
            text="",
            color=(1, 0, 0, 1),
            size_hint=(1, None),
            height=40,
            font_size=14,
            italic=True
        )
        layout.add_widget(self.status_label)

        self.add_widget(layout)

    def verify_credentials(self, instance):
        username = self.username_input.text
        password = self.password_input.text

        if username == "Mithun" and password == "Mithun1701":
            self.status_label.color = (0, 1, 0, 1)  
            self.status_label.text = "Login successful!"
            self.manager.current = 'menu'
        else:
            self.status_label.color = (1, 0, 0, 1) 
            self.status_label.text = "Invalid username or password."

class MenuScreen(Screen):
    def __init__(self, **kwargs):
        super(MenuScreen, self).__init__(**kwargs)
        self.build_ui()

    def build_ui(self):
        layout = BoxLayout(orientation='vertical', padding=20, spacing=20)

        header = Label(
            text="",
            font_size=32,
            color=(0.2, 0.4, 0.6, 1),
            size_hint=(1, None),
            height=50,
            bold=True,
            underline=True
        )
        layout.add_widget(header)

        layout.add_widget(Widget(size_hint=(1, 0.2)))

        top_layout = BoxLayout(size_hint=(1, None), height=50, spacing=10)

        back_button = Button(
            text="Back",
            size_hint=(None, None),
            size=(80, 40),
            background_normal='',
            background_color=(0.8, 0.8, 0.8, 1),
            color=(0, 0, 0, 1),
            font_size=16,
            bold=True
        )
        back_button.bind(on_press=self.go_back)
        top_layout.add_widget(back_button)

        layout.add_widget(top_layout)

        sos_button = Button(
            text="SOS",
            size_hint=(None, None),
            size=(150, 40),
            background_normal='',
            background_color=(1, 0, 0, 1),
            color=(1, 1, 1, 1),
            font_size=16,
            pos_hint={'center_x': 0.5},
            bold=True
        )
        sos_button.bind(on_press=self.sos_action)
        layout.add_widget(sos_button)

        guidelines_label = Label(
            text="Guidelines:",
            font_size=16,
            color=(0, 0, 0, 1),
            size_hint=(1, None),
            height=30
        )
        layout.add_widget(guidelines_label)

        guidelines_text = TextInput(
            text="Here are some guidelines:\n1. Stay calm and assess the situation.\n2. Ensure your safety first.\n3. Contact emergency services if needed.\n4. Provide clear and concise information.",
            multiline=True,
            size_hint=(1, None),
            height=200,
            readonly=True,
            background_color=(1, 1, 1, 1),
            foreground_color=(0, 0, 0, 1),
            font_size=14,
            padding=[10, 10, 10, 10],
            cursor_color=(0, 0, 0, 1)
        )
        layout.add_widget(guidelines_text)

        self.add_widget(layout)

    def go_back(self, instance):
        self.manager.current = 'login'

    def sos_action(self, instance):
        self.title = "Critical Helper"

        Window.size = (360, 640)

        layout = BoxLayout(orientation='vertical', padding=20, spacing=20)
        layout.bind(minimum_height=layout.setter('height'))

        header = Label(
            text="Critical Helper",
            font_size=32,
            color=(0.2, 0.4, 0.6, 1),
            size_hint=(1, None),
            height=50,
            bold=True,
            underline=True
        )
        layout.add_widget(header)

        layout.add_widget(Widget(size_hint=(1, 0.2))) 

        label1 = Label(
            text="Enter your message:",
            color=(0, 0, 0, 1),
            size_hint=(1, None),
            height=30,
            font_size=16
        )
        layout.add_widget(label1)

        self.message_input = TextInput(
            hint_text="Message",
            multiline=True,
            size_hint=(1, None),
            height=120,
            background_color=(1, 1, 1, 1),
            foreground_color=(0, 0, 0, 1),
            font_size=14,
            padding=[10, 10, 10, 10],
            cursor_color=(0, 0, 0, 1)
        )
        self.message_input.bind(on_text_validate=self.send_sos) 
        layout.add_widget(self.message_input)

        layout.add_widget(Widget(size_hint=(1, 0.2))) 

        self.send_button = Button(
            text="SOS",
            size_hint=(None, None),
            size=(150, 40),
            background_normal='',
            background_color=(1, 0, 0, 1),
            color=(1, 1, 1, 1),
            font_size=16,
            pos_hint={'center_x': 0.5},
            bold=True
        )
        self.send_button.bind(on_press=self.send_sos)
        layout.add_widget(self.send_button)

        self.status_label = Label(
            text="",
            color=(1, 0, 0, 1),
            size_hint=(1, None),
            height=40,
            font_size=14,
            italic=True
        )
        layout.add_widget(self.status_label)

        scroll_view = ScrollView()
        scroll_view.add_widget(layout)
        self.add_widget(scroll_view)

    def send_sos(self, instance):
        message = self.message_input.text
        phone_number = '+919361123237'

        if message:
            self.send_sms(message, phone_number)
            self.status_label.text = "SOS message sent!"
        else:
            self.status_label.text = "Please enter a message."

    def send_sms(self, message, phone_number):
        account_sid = os.getenv("TWILIO_ACCOUNT_SID", "")
        auth_token = os.getenv("TWILIO_AUTH_TOKEN", "")
        client = Client(account_sid, auth_token)

        sms = client.messages.create(
            body=message,
            from_='+13374856241',
            to=phone_number
        )
        print(f"Message sent to {phone_number}: {sms.sid}")

class MyApp(App):
    def build(self):
        sm = ScreenManager(transition=SlideTransition())
        sm.add_widget(LoginScreen(name='login'))
        sm.add_widget(MenuScreen(name='menu'))
        
        return sm

if __name__ == '__main__':
    MyApp().run()

