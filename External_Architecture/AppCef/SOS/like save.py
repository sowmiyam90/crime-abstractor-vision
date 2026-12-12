from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.core.window import Window
from kivy.uix.scrollview import ScrollView
from kivy.graphics import Color, RoundedRectangle

# Set the window size
Window.size = (360, 640)

class SOSApp(App):
    def build(self):
        self.title = "SOS Sender"
        self.phone_number_fields = []

        layout = BoxLayout(orientation='vertical', padding=20, spacing=20, size_hint=(1, None))
        layout.bind(minimum_height=layout.setter('height'))

        # Set background color
        with layout.canvas.before:
            Color(0.95, 0.95, 0.95, 1)  # Light grey background
            self.rect = RoundedRectangle(size=(Window.width, Window.height), radius=[20])

        header = Label(text="SOS Sender", font_size=32, color=(0.2, 0.4, 0.6, 1), size_hint=(1, None), height=50)
        layout.add_widget(header)

        label1 = Label(text="Enter your message:", color=(0, 0, 0, 1), size_hint=(1, None), height=30)
        layout.add_widget(label1)

        self.message_input = TextInput(hint_text="SOS message", multiline=True, size_hint=(1, None), height=120, background_color=(1, 1, 1, 1), foreground_color=(0, 0, 0, 1))
        layout.add_widget(self.message_input)

        self.phone_label = Label(text="Enter recipient phone numbers:", color=(0, 0, 0, 1), size_hint=(1, None), height=30)
        layout.add_widget(self.phone_label)

        self.add_phone_number_field(layout)

        self.add_phone_button = Button(text="+", size_hint=(1, None), height=40, background_normal='', background_color=(0.2, 0.6, 0.8, 1), color=(1, 1, 1, 1))
        self.add_phone_button.bind(on_press=self.add_phone_number)
        layout.add_widget(self.add_phone_button)

        self.send_button = Button(text="Send SOS", size_hint=(1, None), height=60, background_normal='', background_color=(1, 0, 0, 1), color=(1, 1, 1, 1), font_size=20)
        self.send_button.bind(on_press=self.send_sos)
        with self.send_button.canvas.before:
            Color(1, 0, 0, 1)
            self.send_button.rect = RoundedRectangle(size=(self.send_button.width, self.send_button.height), radius=[30])
        layout.add_widget(self.send_button)

        self.status_label = Label(text="", color=(1, 0, 0, 1), size_hint=(1, None), height=40)
        layout.add_widget(self.status_label)

        scroll_view = ScrollView(size_hint=(1, 1))
        scroll_view.add_widget(layout)
        return scroll_view

    def add_phone_number_field(self, layout):
        phone_input = TextInput(hint_text="Phone number", size_hint=(1, None), height=40, background_color=(1, 1, 1, 1), foreground_color=(0, 0, 0, 1))
        self.phone_number_fields.append(phone_input)
        layout.add_widget(phone_input)

    def add_phone_number(self, instance):
        if len(self.phone_number_fields) < 4:
            self.add_phone_number_field(instance.parent)

    def send_sos(self, instance):
        message = self.message_input.text
        phone_numbers = [field.text for field in self.phone_number_fields if field.text.strip()]

        if message and phone_numbers:
            self.send_sms(message, phone_numbers)
            self.status_label.text = "SOS message sent!"
        else:
            self.status_label.text = "Please enter a message and at least one phone number."

    def send_sms(self, message, phone_numbers):
        # Implement SMS sending functionality here
        # Placeholder for SMS sending logic
        print(f"Sending message: {message}")
        for number in phone_numbers:
            print(f"Sending to: {number}")

if __name__ == '__main__':
    SOSApp().run()
