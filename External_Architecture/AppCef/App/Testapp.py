from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.scrollview import ScrollView
from kivy.core.window import Window
from kivy.graphics import Color, RoundedRectangle
from joblib import load

class ChatBotApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = load(r'C:\Users\mmith\OneDrive\Desktop\STUDIES\PROJECT\1.Project\Project Expo\AppCef\App\chatbot_model1.joblib')

    def build(self):
        Window.size = (360, 640) 
        
        layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        scroll_view = ScrollView()
        self.messages_layout = BoxLayout(orientation='vertical', size_hint_y=None, spacing=10, padding=[10, 10, 10, 10])
        self.messages_layout.bind(minimum_height=self.messages_layout.setter('height'))
        scroll_view.add_widget(self.messages_layout)
        
        input_layout = BoxLayout(size_hint_y=None, height=70, spacing=10, padding=[10, 10, 10, 10])
        
        self.user_input = TextInput(
            hint_text='Type your message here...', 
            multiline=False, 
            font_size=14, 
            size_hint_x=0.8,
            background_color=(0.95, 0.95, 0.95, 1),
            foreground_color=(0, 0, 0, 1),
            cursor_color=(0, 0, 0, 1),
            padding=[10, 10, 10, 10],
            background_active='',
            background_normal=''
        )
        self.user_input.bind(on_text_validate=self.send_message)
        
        send_button = Button(
            text='Send', 
            size_hint_x=0.2,
            background_normal='',
            background_color=(0.2, 0.6, 1, 1),
            color=(1, 1, 1, 1),
            font_size=14,
            on_press=self.send_message
        )
        
        input_layout.add_widget(self.user_input)
        input_layout.add_widget(send_button)
        
        layout.add_widget(scroll_view)
        layout.add_widget(input_layout)
        
        return layout

    def send_message(self, instance):
        user_input_text = self.user_input.text.lower()
        if not user_input_text.strip():
            return  # Ignore empty messages

        user_message = Label(
            text=f'You: {user_input_text}', 
            size_hint_y=None, 
            height=30,
            halign='left',
            valign='middle',
            padding=[10, 10],
            font_size=10,
            color=(0, 0, 0, 1)
        )
        with user_message.canvas.before:
            Color(0.8, 0.9, 1, 1)
            self.rect = RoundedRectangle(size=user_message.size, pos=user_message.pos, radius=[10])
            user_message.bind(pos=self.update_rect, size=self.update_rect)

        self.messages_layout.add_widget(user_message)
        
        response = self.model.predict([user_input_text])[0]
        bot_response = Label(
            text=f'Chatbot: {response}', 
            size_hint_y=None, 
            height=30,
            halign='left',
            valign='middle',
            padding=[10, 10],
            font_size=10,
            color=(0, 0, 0, 1)
        )
        with bot_response.canvas.before:
            Color(1, 1, 0.8, 1)
            self.rect = RoundedRectangle(size=bot_response.size, pos=bot_response.pos, radius=[10])
            bot_response.bind(pos=self.update_rect, size=self.update_rect)

        self.messages_layout.add_widget(bot_response)
        
        self.messages_layout.height += user_message.height + bot_response.height
        self.user_input.text = '' 
        self.messages_layout.parent.scroll_y = 1

    def update_rect(self, instance, value):
        instance.canvas.before.clear()
        with instance.canvas.before:
            Color(0.8, 0.9, 1, 1) if instance.text.startswith('You:') else Color(1, 1, 0.8, 1)
            RoundedRectangle(size=instance.size, pos=instance.pos, radius=[10])

if __name__ == '__main__':
    ChatBotApp().run()
