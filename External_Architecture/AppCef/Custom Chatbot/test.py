from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.scrollview import ScrollView
from kivy.core.window import Window
from kivy.graphics import Color, LinearGradient, Rectangle

from joblib import load

class ChatBotApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = load('chatbot_model.joblib')

    def build(self):
        # Set window size to emulate a mobile device
        Window.size = (360, 640)  # Width x Height
        
        layout = BoxLayout(orientation='vertical')
        
        # Add gradient background
        with layout.canvas.before:
            Color(0.6, 0.8, 1, 1)  # Light blue color
            self.gradient = LinearGradient(
                points=(0, 0, 0, Window.height),
                colors=[(0.1, 0.5, 1, 1), (0.6, 0.8, 1, 1)],  # Dark blue to light blue gradient
            )
            self.gradient_rect = Rectangle(size=Window.size, pos=layout.pos)
            self.gradient_rect.texture = self.gradient
            
        # Scrollable view for messages
        scroll_view = ScrollView()
        self.messages_layout = BoxLayout(orientation='vertical', size_hint_y=None)
        scroll_view.add_widget(self.messages_layout)
        
        self.user_input = TextInput(hint_text='Type your message here...', multiline=False, background_color=(1, 1, 1, 0.5))
        self.user_input.bind(on_text_validate=self.send_message)  # Bind Enter key press to send message
        send_button = Button(text='Send', on_press=self.send_message, background_color=(0.1, 0.5, 1, 1))
        
        layout.add_widget(scroll_view)
        layout.add_widget(self.user_input)
        layout.add_widget(send_button)
        
        return layout

    def send_message(self, instance):
        user_input_text = self.user_input.text.lower()
        
        # Add user message to the messages layout
        user_message = Label(text=f'You: {user_input_text}', size_hint_y=None, height=30)
        self.messages_layout.add_widget(user_message)
        
        # Get response from the model
        response = self.model.predict([user_input_text])[0]
        bot_response = Label(text=f'Chatbot: {response}', size_hint_y=None, height=30)
        self.messages_layout.add_widget(bot_response)
        
        # Scroll to the bottom of the messages layout
        self.messages_layout.height += 30  # Increase height to accommodate new message
        self.user_input.text = ''  # Clear user input
        self.messages_layout.parent.scroll_y = 0  # Scroll to the bottom

if __name__ == '__main__':
    ChatBotApp().run()
