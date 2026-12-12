from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.core.window import Window
from kivy.uix.scrollview import ScrollView
from kivy.uix.widget import Widget
import os
from twilio.rest import Client

class SOSApp(App):
    def build(self):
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

        layout.add_widget(Widget(size_hint=(1, 0.2)))  # Spacer to move the text input down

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
        self.message_input.bind(on_text_validate=self.send_sos)  # Bind Enter key press event
        layout.add_widget(self.message_input)

        layout.add_widget(Widget(size_hint=(1, 0.2)))  # Spacer to move the button down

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
        return scroll_view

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

if __name__ == '__main__':
    SOSApp().run()
