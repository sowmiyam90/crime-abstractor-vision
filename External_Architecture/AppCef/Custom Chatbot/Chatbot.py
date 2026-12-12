from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.button import Button
from kivy.uix.scrollview import ScrollView
from kivy.core.window import Window
from joblib import load

class ChatBotApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = load(r'C:\Users\mmith\OneDrive\Desktop\STUDIES\PROJECT\1.Project\Project Expo\AppCef\App\chatbot_model.joblib')

    def build(self):
      
        Window.size = (360, 640) 
        
        layout = BoxLayout(orientation='vertical')
        
        
        scroll_view = ScrollView()
        self.messages_layout = BoxLayout(orientation='vertical', size_hint_y=None)
        scroll_view.add_widget(self.messages_layout)
        
        self.user_input = TextInput(hint_text='Type your message here...', multiline=False)
        self.user_input.bind(on_text_validate=self.send_message)
        send_button = Button(text='Send', on_press=self.send_message)
        
        layout.add_widget(scroll_view)
        layout.add_widget(self.user_input)
        layout.add_widget(send_button)
        
        return layout

    def send_message(self, instance):
        user_input_text = self.user_input.text.lower()
        

        user_message = Label(text=f'You: {user_input_text}', size_hint_y=None, height=30)
        self.messages_layout.add_widget(user_message)
        

        response = self.model.predict([user_input_text])[0]
        bot_response = Label(text=f'Chatbot: {response}', size_hint_y=None, height=30)
        self.messages_layout.add_widget(bot_response)
        

        self.messages_layout.height += 30  
        self.user_input.text = '' 
        self.messages_layout.parent.scroll_y = 0 

if __name__ == '__main__':
    ChatBotApp().run()
