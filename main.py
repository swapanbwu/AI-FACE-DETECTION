"""
🎯 Smart Face Recognition Attendance System
Modern Dark Theme GUI with Premium Design
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageDraw
import cv2
import threading
import time
from datetime import date, datetime
import os

from config import (
    WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT,
    PRIMARY_COLOR, SECONDARY_COLOR, SUCCESS_COLOR, ERROR_COLOR, WARNING_COLOR,
    BG_COLOR, CARD_COLOR, CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT
)
from face_recognition_module import FaceRecognitionManager
from attendance_manager import AttendanceManager

# Modern Color Scheme
COLORS = {
    'bg_dark': '#0F0F1A',
    'bg_card': '#1A1A2E',
    'bg_card_hover': '#252542',
    'primary': '#6C63FF',
    'primary_dark': '#5A52D5',
    'success': '#00D9A5',
    'success_dark': '#00B88A',
    'danger': '#FF6B6B',
    'danger_dark': '#E55555',
    'warning': '#FFB347',
    'text_primary': '#FFFFFF',
    'text_secondary': '#8B8B9A',
    'text_muted': '#5A5A6E',
    'border': '#2D2D44',
    'accent1': '#6C63FF',
    'accent2': '#00D9A5',
    'gradient_start': '#6C63FF',
    'gradient_end': '#00D9A5',
}


class ModernButton(tk.Canvas):
    """Custom modern button with hover effects"""
    def __init__(self, parent, text, command=None, style='primary', width=150, height=40, **kwargs):
        super().__init__(parent, width=width, height=height, 
                        bg=COLORS['bg_card'], highlightthickness=0, **kwargs)
        
        self.command = command
        self.text = text
        self.width = width
        self.height = height
        self.style = style
        
        # Colors based on style
        self.colors = {
            'primary': (COLORS['primary'], COLORS['primary_dark']),
            'success': (COLORS['success'], COLORS['success_dark']),
            'danger': (COLORS['danger'], COLORS['danger_dark']),
            'warning': (COLORS['warning'], '#E5A030'),
        }
        
        self.normal_color = self.colors.get(style, self.colors['primary'])[0]
        self.hover_color = self.colors.get(style, self.colors['primary'])[1]
        self.current_color = self.normal_color
        
        self.draw_button()
        
        # Bind events
        self.bind('<Enter>', self.on_enter)
        self.bind('<Leave>', self.on_leave)
        self.bind('<Button-1>', self.on_click)
    
    def draw_button(self):
        self.delete('all')
        
        # Draw rounded rectangle
        radius = 8
        self.create_rounded_rect(2, 2, self.width-2, self.height-2, 
                                radius, fill=self.current_color, outline='')
        
        # Draw text
        self.create_text(self.width//2, self.height//2, text=self.text,
                        fill='white', font=('Segoe UI', 10, 'bold'))
    
    def create_rounded_rect(self, x1, y1, x2, y2, radius, **kwargs):
        points = [
            x1+radius, y1,
            x2-radius, y1,
            x2, y1,
            x2, y1+radius,
            x2, y2-radius,
            x2, y2,
            x2-radius, y2,
            x1+radius, y2,
            x1, y2,
            x1, y2-radius,
            x1, y1+radius,
            x1, y1,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)
    
    def on_enter(self, event):
        self.current_color = self.hover_color
        self.draw_button()
        self.config(cursor='hand2')
    
    def on_leave(self, event):
        self.current_color = self.normal_color
        self.draw_button()
    
    def on_click(self, event):
        if self.command:
            self.command()


class GlowingCard(tk.Frame):
    """Modern card with subtle glow effect"""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=COLORS['bg_card'], **kwargs)
        self.configure(highlightbackground=COLORS['border'], 
                      highlightthickness=1)


class FaceAttendanceApp:
    """Main Application Class with Modern Dark Theme GUI"""
    
    def __init__(self, root):
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.root.configure(bg=COLORS['bg_dark'])
        self.root.resizable(True, True)
        
        # Try to set window icon (optional)
        try:
            self.root.iconbitmap('icon.ico')
        except:
            pass
        
        # Initialize managers
        self.face_manager = FaceRecognitionManager()
        self.attendance_manager = AttendanceManager()
        
        # Camera variables
        self.cap = None
        self.is_camera_running = False
        self.is_recognizing = False
        self.current_frame = None
        
        # Animation variables
        self.pulse_state = 0
        
        # Create GUI components
        self.create_widgets()
        
        # Start animations
        self.animate_pulse()
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def animate_pulse(self):
        """Animate pulsing elements"""
        self.pulse_state = (self.pulse_state + 1) % 360
        self.root.after(50, self.animate_pulse)
    
    def create_widgets(self):
        """Create all GUI widgets"""
        # Main container with padding
        main_container = tk.Frame(self.root, bg=COLORS['bg_dark'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)
        
        # Header
        self.create_header(main_container)
        
        # Content area
        content_frame = tk.Frame(main_container, bg=COLORS['bg_dark'])
        content_frame.pack(fill=tk.BOTH, expand=True, pady=15)
        
        # Left side - Camera view
        self.create_camera_panel(content_frame)
        
        # Right side - Controls
        self.create_control_panel(content_frame)
        
        # Bottom - Status bar
        self.create_status_bar(main_container)
    
    def create_header(self, parent):
        """Create modern header"""
        header_frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Left side - Logo and title
        left_frame = tk.Frame(header_frame, bg=COLORS['bg_dark'])
        left_frame.pack(side=tk.LEFT)
        
        # Animated logo circle
        self.logo_canvas = tk.Canvas(left_frame, width=50, height=50, 
                                     bg=COLORS['bg_dark'], highlightthickness=0)
        self.logo_canvas.pack(side=tk.LEFT, padx=(0, 15))
        self.draw_logo()
        
        # Title
        title_frame = tk.Frame(left_frame, bg=COLORS['bg_dark'])
        title_frame.pack(side=tk.LEFT)
        
        title_label = tk.Label(title_frame, 
                              text="Smart Attendance",
                              font=('Segoe UI', 22, 'bold'),
                              bg=COLORS['bg_dark'],
                              fg=COLORS['text_primary'])
        title_label.pack(anchor='w')
        
        subtitle_label = tk.Label(title_frame,
                                 text="Face Recognition System",
                                 font=('Segoe UI', 11),
                                 bg=COLORS['bg_dark'],
                                 fg=COLORS['text_secondary'])
        subtitle_label.pack(anchor='w')
        
        # Right side - Date/Time and stats
        right_frame = tk.Frame(header_frame, bg=COLORS['bg_dark'])
        right_frame.pack(side=tk.RIGHT)
        
        # Stats cards
        self.create_stat_cards(right_frame)
    
    def draw_logo(self):
        """Draw animated logo"""
        self.logo_canvas.delete('all')
        
        # Outer ring with gradient effect
        self.logo_canvas.create_oval(5, 5, 45, 45, 
                                     outline=COLORS['primary'], width=3)
        
        # Inner face icon
        self.logo_canvas.create_oval(15, 12, 35, 32, 
                                     outline=COLORS['success'], width=2)
        self.logo_canvas.create_arc(18, 25, 32, 40, 
                                    start=0, extent=-180,
                                    outline=COLORS['success'], width=2, style='arc')
    
    def create_stat_cards(self, parent):
        """Create mini stat cards in header"""
        stats_frame = tk.Frame(parent, bg=COLORS['bg_dark'])
        stats_frame.pack(side=tk.RIGHT)
        
        # Date card
        date_card = tk.Frame(stats_frame, bg=COLORS['bg_card'], padx=15, pady=8)
        date_card.pack(side=tk.LEFT, padx=5)
        
        self.datetime_var = tk.StringVar()
        date_label = tk.Label(date_card, textvariable=self.datetime_var,
                             font=('Segoe UI', 10),
                             bg=COLORS['bg_card'],
                             fg=COLORS['text_primary'])
        date_label.pack()
        self.update_datetime()
        
        # Registered faces card
        faces_card = tk.Frame(stats_frame, bg=COLORS['bg_card'], padx=15, pady=8)
        faces_card.pack(side=tk.LEFT, padx=5)
        
        self.face_count_var = tk.StringVar(value="👤 0 Registered")
        faces_label = tk.Label(faces_card, textvariable=self.face_count_var,
                              font=('Segoe UI', 10, 'bold'),
                              bg=COLORS['bg_card'],
                              fg=COLORS['success'])
        faces_label.pack()
        self.update_face_count()
        
        # Today's attendance card
        att_card = tk.Frame(stats_frame, bg=COLORS['bg_card'], padx=15, pady=8)
        att_card.pack(side=tk.LEFT, padx=5)
        
        self.today_count_var = tk.StringVar(value="✓ 0 Present Today")
        att_label = tk.Label(att_card, textvariable=self.today_count_var,
                            font=('Segoe UI', 10, 'bold'),
                            bg=COLORS['bg_card'],
                            fg=COLORS['primary'])
        att_label.pack()
        self.update_today_count()
    
    def update_datetime(self):
        """Update date and time"""
        now = datetime.now()
        self.datetime_var.set(f"📅 {now.strftime('%b %d, %Y')} | 🕐 {now.strftime('%I:%M %p')}")
        self.root.after(1000, self.update_datetime)
    
    def update_face_count(self):
        """Update registered face count"""
        count = self.face_manager.get_face_count()
        self.face_count_var.set(f"👤 {count} Registered")
    
    def update_today_count(self):
        """Update today's attendance count"""
        count = self.attendance_manager.get_today_count()
        self.today_count_var.set(f"✓ {count} Present Today")
    
    def create_camera_panel(self, parent):
        """Create camera display panel"""
        camera_container = GlowingCard(parent)
        camera_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 15))
        
        # Camera header
        cam_header = tk.Frame(camera_container, bg=COLORS['bg_card'])
        cam_header.pack(fill=tk.X, padx=15, pady=10)
        
        # Status indicator
        self.status_indicator = tk.Canvas(cam_header, width=12, height=12,
                                         bg=COLORS['bg_card'], highlightthickness=0)
        self.status_indicator.pack(side=tk.LEFT, padx=(0, 10))
        self.status_indicator.create_oval(2, 2, 10, 10, fill=COLORS['text_muted'], outline='')
        
        cam_title = tk.Label(cam_header,
                            text="Live Camera Feed",
                            font=('Segoe UI', 14, 'bold'),
                            bg=COLORS['bg_card'],
                            fg=COLORS['text_primary'])
        cam_title.pack(side=tk.LEFT)
        
        # Recognition status badge
        self.recognition_badge = tk.Label(cam_header,
                                         text="● STANDBY",
                                         font=('Segoe UI', 9, 'bold'),
                                         bg=COLORS['bg_card'],
                                         fg=COLORS['text_muted'])
        self.recognition_badge.pack(side=tk.RIGHT)
        
        # Camera canvas
        canvas_frame = tk.Frame(camera_container, bg='#000000')
        canvas_frame.pack(padx=15, pady=5)
        
        self.camera_canvas = tk.Canvas(canvas_frame,
                                       width=FRAME_WIDTH,
                                       height=FRAME_HEIGHT,
                                       bg='#0a0a14',
                                       highlightthickness=2,
                                       highlightbackground=COLORS['border'])
        self.camera_canvas.pack()
        
        # Draw placeholder
        self.draw_camera_placeholder()
        
        # Control buttons
        btn_frame = tk.Frame(camera_container, bg=COLORS['bg_card'])
        btn_frame.pack(pady=15)
        
        self.start_cam_btn = ModernButton(btn_frame, "▶  Start Camera", 
                                         self.start_camera, style='success', width=160)
        self.start_cam_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_cam_btn = ModernButton(btn_frame, "⏹  Stop Camera",
                                        self.stop_camera, style='danger', width=160)
        self.stop_cam_btn.pack(side=tk.LEFT, padx=5)
        
        self.recognize_btn = ModernButton(btn_frame, "🔍  Start Recognition",
                                         self.toggle_recognition, style='primary', width=180)
        self.recognize_btn.pack(side=tk.LEFT, padx=5)
    
    def draw_camera_placeholder(self):
        """Draw camera placeholder"""
        self.camera_canvas.delete('all')
        
        # Draw camera icon
        cx, cy = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
        
        # Camera body
        self.camera_canvas.create_rectangle(cx-40, cy-25, cx+40, cy+25,
                                           outline=COLORS['text_muted'], width=2)
        # Lens
        self.camera_canvas.create_oval(cx-15, cy-15, cx+15, cy+15,
                                      outline=COLORS['text_muted'], width=2)
        # Flash
        self.camera_canvas.create_rectangle(cx+25, cy-20, cx+35, cy-10,
                                           outline=COLORS['text_muted'], width=2)
        
        # Text
        self.camera_canvas.create_text(cx, cy + 60,
                                       text="Click 'Start Camera' to begin",
                                       fill=COLORS['text_secondary'],
                                       font=('Segoe UI', 12))
    
    def create_control_panel(self, parent):
        """Create control panel"""
        control_container = GlowingCard(parent)
        control_container.pack(side=tk.RIGHT, fill=tk.BOTH, ipadx=10, ipady=5)
        control_container.configure(width=380)
        
        # Create notebook with custom style
        style = ttk.Style()
        style.configure('Modern.TNotebook', background=COLORS['bg_card'])
        style.configure('Modern.TNotebook.Tab', 
                       background=COLORS['bg_card'],
                       foreground=COLORS['text_secondary'],
                       padding=[15, 8],
                       font=('Segoe UI', 10))
        style.map('Modern.TNotebook.Tab',
                 background=[('selected', COLORS['primary'])],
                 foreground=[('selected', 'white')])
        
        notebook = ttk.Notebook(control_container, style='Modern.TNotebook')
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tabs
        self.create_registration_tab(notebook)
        self.create_attendance_tab(notebook)
        self.create_manage_tab(notebook)
        self.create_reports_tab(notebook)
    
    def create_registration_tab(self, notebook):
        """Create registration tab"""
        reg_frame = tk.Frame(notebook, bg=COLORS['bg_card'])
        notebook.add(reg_frame, text="  📝 Register  ")
        
        # Header
        header = tk.Label(reg_frame,
                         text="Register New Face",
                         font=('Segoe UI', 16, 'bold'),
                         bg=COLORS['bg_card'],
                         fg=COLORS['text_primary'])
        header.pack(pady=(20, 5))
        
        desc = tk.Label(reg_frame,
                       text="Add a new person to the system",
                       font=('Segoe UI', 10),
                       bg=COLORS['bg_card'],
                       fg=COLORS['text_secondary'])
        desc.pack(pady=(0, 20))
        
        # Name input
        input_frame = tk.Frame(reg_frame, bg=COLORS['bg_card'])
        input_frame.pack(pady=10, padx=30, fill=tk.X)
        
        name_label = tk.Label(input_frame,
                             text="Person's Name",
                             font=('Segoe UI', 10, 'bold'),
                             bg=COLORS['bg_card'],
                             fg=COLORS['text_primary'])
        name_label.pack(anchor='w')
        
        # Custom entry with dark theme
        entry_frame = tk.Frame(input_frame, bg=COLORS['border'], padx=2, pady=2)
        entry_frame.pack(fill=tk.X, pady=5)
        
        self.name_entry = tk.Entry(entry_frame,
                                   font=('Segoe UI', 12),
                                   bg=COLORS['bg_dark'],
                                   fg=COLORS['text_primary'],
                                   insertbackground=COLORS['primary'],
                                   relief='flat',
                                   width=30)
        self.name_entry.pack(fill=tk.X, ipady=8, padx=1, pady=1)
        
        # Buttons
        btn_frame = tk.Frame(reg_frame, bg=COLORS['bg_card'])
        btn_frame.pack(pady=20)
        
        capture_btn = ModernButton(btn_frame, "📸 Capture & Register",
                                  self.capture_and_register, style='success', width=200)
        capture_btn.pack(pady=5)
        
        upload_btn = ModernButton(btn_frame, "📁 Upload Image",
                                 self.upload_and_register, style='primary', width=200)
        upload_btn.pack(pady=5)
        
        # Status
        self.reg_status_var = tk.StringVar(value="Enter name and capture/upload face")
        status_label = tk.Label(reg_frame,
                               textvariable=self.reg_status_var,
                               font=('Segoe UI', 10),
                               bg=COLORS['bg_card'],
                               fg=COLORS['text_secondary'],
                               wraplength=280)
        status_label.pack(pady=10)
    
    def create_attendance_tab(self, notebook):
        """Create attendance tab"""
        att_frame = tk.Frame(notebook, bg=COLORS['bg_card'])
        notebook.add(att_frame, text="  📋 Attendance  ")
        
        # Header
        header = tk.Label(att_frame,
                         text="Today's Attendance",
                         font=('Segoe UI', 16, 'bold'),
                         bg=COLORS['bg_card'],
                         fg=COLORS['text_primary'])
        header.pack(pady=(20, 5))
        
        # Stats
        self.stats_var = tk.StringVar()
        stats_label = tk.Label(att_frame,
                              textvariable=self.stats_var,
                              font=('Segoe UI', 11),
                              bg=COLORS['bg_card'],
                              fg=COLORS['success'])
        stats_label.pack(pady=(5, 15))
        self.update_stats()
        
        # Treeview with custom style
        style = ttk.Style()
        style.configure("Dark.Treeview",
                       background=COLORS['bg_dark'],
                       foreground=COLORS['text_primary'],
                       fieldbackground=COLORS['bg_dark'],
                       font=('Segoe UI', 10))
        style.configure("Dark.Treeview.Heading",
                       background=COLORS['bg_card'],
                       foreground=COLORS['text_primary'],
                       font=('Segoe UI', 10, 'bold'))
        
        list_frame = tk.Frame(att_frame, bg=COLORS['bg_card'])
        list_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)
        
        columns = ('Name', 'Time', 'Confidence')
        self.attendance_tree = ttk.Treeview(list_frame, columns=columns, 
                                           show='headings', height=8,
                                           style='Dark.Treeview')
        
        self.attendance_tree.heading('Name', text='👤 Name')
        self.attendance_tree.heading('Time', text='🕐 Time')
        self.attendance_tree.heading('Confidence', text='📊 Match')
        
        self.attendance_tree.column('Name', width=120)
        self.attendance_tree.column('Time', width=80)
        self.attendance_tree.column('Confidence', width=80)
        
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL,
                                 command=self.attendance_tree.yview)
        self.attendance_tree.configure(yscrollcommand=scrollbar.set)
        
        self.attendance_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Refresh button
        refresh_btn = ModernButton(att_frame, "🔄 Refresh",
                                  self.refresh_attendance_list, style='primary', width=120)
        refresh_btn.pack(pady=15)
        
        self.refresh_attendance_list()
    
    def create_manage_tab(self, notebook):
        """Create manage faces tab"""
        manage_frame = tk.Frame(notebook, bg=COLORS['bg_card'])
        notebook.add(manage_frame, text="  👥 Manage  ")
        
        # Header
        header = tk.Label(manage_frame,
                         text="Registered Faces",
                         font=('Segoe UI', 16, 'bold'),
                         bg=COLORS['bg_card'],
                         fg=COLORS['text_primary'])
        header.pack(pady=(20, 15))
        
        # Listbox with dark theme
        list_frame = tk.Frame(manage_frame, bg=COLORS['border'], padx=2, pady=2)
        list_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)
        
        self.faces_listbox = tk.Listbox(list_frame,
                                        font=('Segoe UI', 11),
                                        bg=COLORS['bg_dark'],
                                        fg=COLORS['text_primary'],
                                        selectbackground=COLORS['primary'],
                                        selectforeground='white',
                                        height=10,
                                        relief='flat',
                                        highlightthickness=0)
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL,
                                 command=self.faces_listbox.yview)
        self.faces_listbox.configure(yscrollcommand=scrollbar.set)
        
        self.faces_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Buttons
        btn_frame = tk.Frame(manage_frame, bg=COLORS['bg_card'])
        btn_frame.pack(pady=15)
        
        refresh_btn = ModernButton(btn_frame, "🔄 Refresh",
                                  self.refresh_faces_list, style='primary', width=120)
        refresh_btn.pack(side=tk.LEFT, padx=5)
        
        delete_btn = ModernButton(btn_frame, "🗑️ Delete",
                                 self.delete_selected_face, style='danger', width=120)
        delete_btn.pack(side=tk.LEFT, padx=5)
        
        self.refresh_faces_list()
    
    def create_reports_tab(self, notebook):
        """Create reports tab"""
        reports_frame = tk.Frame(notebook, bg=COLORS['bg_card'])
        notebook.add(reports_frame, text="  📊 Reports  ")
        
        # Header
        header = tk.Label(reports_frame,
                         text="Attendance Reports",
                         font=('Segoe UI', 16, 'bold'),
                         bg=COLORS['bg_card'],
                         fg=COLORS['text_primary'])
        header.pack(pady=(20, 15))
        
        # Date input
        input_frame = tk.Frame(reports_frame, bg=COLORS['bg_card'])
        input_frame.pack(pady=10, padx=30, fill=tk.X)
        
        date_label = tk.Label(input_frame,
                             text="Select Date (YYYY-MM-DD)",
                             font=('Segoe UI', 10, 'bold'),
                             bg=COLORS['bg_card'],
                             fg=COLORS['text_primary'])
        date_label.pack(anchor='w')
        
        entry_frame = tk.Frame(input_frame, bg=COLORS['border'], padx=2, pady=2)
        entry_frame.pack(fill=tk.X, pady=5)
        
        self.date_entry = tk.Entry(entry_frame,
                                   font=('Segoe UI', 12),
                                   bg=COLORS['bg_dark'],
                                   fg=COLORS['text_primary'],
                                   insertbackground=COLORS['primary'],
                                   relief='flat')
        self.date_entry.insert(0, date.today().strftime("%Y-%m-%d"))
        self.date_entry.pack(fill=tk.X, ipady=8, padx=1, pady=1)
        
        # Buttons
        btn_frame = tk.Frame(reports_frame, bg=COLORS['bg_card'])
        btn_frame.pack(pady=15)
        
        view_btn = ModernButton(btn_frame, "📋 View Report",
                               self.view_date_attendance, style='primary', width=150)
        view_btn.pack(side=tk.LEFT, padx=5)
        
        export_btn = ModernButton(btn_frame, "📁 Export CSV",
                                 self.export_attendance, style='success', width=150)
        export_btn.pack(side=tk.LEFT, padx=5)
        
        # Second row for Excel export button
        btn_frame2 = tk.Frame(reports_frame, bg=COLORS['bg_card'])
        btn_frame2.pack(pady=5)
        
        excel_btn = ModernButton(btn_frame2, "📊 Download Excel",
                                 self.export_attendance_excel, style='warning', width=200)
        excel_btn.pack(pady=5)
        
        # Report display
        text_frame = tk.Frame(reports_frame, bg=COLORS['border'], padx=2, pady=2)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        self.report_text = tk.Text(text_frame,
                                  font=('Consolas', 10),
                                  bg=COLORS['bg_dark'],
                                  fg=COLORS['text_primary'],
                                  insertbackground=COLORS['primary'],
                                  relief='flat',
                                  height=8,
                                  wrap=tk.WORD)
        self.report_text.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
    
    def create_status_bar(self, parent):
        """Create status bar"""
        status_frame = tk.Frame(parent, bg=COLORS['bg_card'], height=40)
        status_frame.pack(fill=tk.X, pady=(10, 0))
        status_frame.pack_propagate(False)
        
        # Status text
        self.status_var = tk.StringVar(value="✨ Ready - Click 'Start Camera' to begin")
        status_label = tk.Label(status_frame,
                               textvariable=self.status_var,
                               font=('Segoe UI', 10),
                               bg=COLORS['bg_card'],
                               fg=COLORS['text_secondary'])
        status_label.pack(side=tk.LEFT, padx=15, pady=10)
        
        # Version info
        version_label = tk.Label(status_frame,
                                text="v2.0 • Made with ❤️",
                                font=('Segoe UI', 9),
                                bg=COLORS['bg_card'],
                                fg=COLORS['text_muted'])
        version_label.pack(side=tk.RIGHT, padx=15, pady=10)
    
    def update_stats(self):
        """Update attendance stats"""
        count = self.attendance_manager.get_today_count()
        today = date.today().strftime("%B %d, %Y")
        self.stats_var.set(f"📅 {today} • {count} people present")
    
    # ==================== CAMERA FUNCTIONS ====================
    
    def start_camera(self):
        """Start camera capture"""
        try:
            self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(CAMERA_INDEX)
            
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            ret, test_frame = self.cap.read()
            if not ret or test_frame is None:
                self.cap.release()
                messagebox.showerror("Error", "Camera cannot read frames")
                return
            
            self.is_camera_running = True
            self.update_camera_status(True)
            self.status_var.set("📹 Camera started - Ready for face recognition")
            
            # Start camera thread
            self.camera_thread = threading.Thread(target=self.update_camera, daemon=True)
            self.camera_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        """Stop camera capture"""
        self.is_camera_running = False
        self.is_recognizing = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.update_camera_status(False)
        self.recognition_badge.configure(text="● STANDBY", fg=COLORS['text_muted'])
        self.status_var.set("⏹ Camera stopped")
        self.draw_camera_placeholder()
    
    def update_camera_status(self, is_running):
        """Update camera status indicator"""
        color = COLORS['success'] if is_running else COLORS['text_muted']
        self.status_indicator.delete('all')
        self.status_indicator.create_oval(2, 2, 10, 10, fill=color, outline='')
    
    def update_camera(self):
        """Update camera frame"""
        frame_fail_count = 0
        max_failures = 10
        
        while self.is_camera_running:
            try:
                if self.cap is None or not self.cap.isOpened():
                    break
                
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    frame_fail_count += 1
                    if frame_fail_count > max_failures:
                        self.root.after(0, lambda: self.status_var.set("❌ Camera error"))
                        break
                    time.sleep(0.05)
                    continue
                
                frame_fail_count = 0
                self.current_frame = frame.copy()
                
                # Recognition with VERIFICATION
                if self.is_recognizing:
                    results = self.face_manager.recognize_faces(frame)
                    
                    for result in results:
                        # Handle both old 3-tuple and new 4-tuple format
                        if len(result) == 4:
                            name, (top, right, bottom, left), confidence, is_verified = result
                        else:
                            name, (top, right, bottom, left), confidence = result
                            is_verified = name != "UNKNOWN" and name != "Unknown"
                        
                        # Color based on verification status
                        if is_verified:
                            color = (0, 217, 165)  # Green for VERIFIED
                            status_text = "VERIFIED"
                            # Only mark attendance for VERIFIED faces
                            success, msg = self.attendance_manager.mark_attendance(name, confidence)
                            if success:
                                self.root.after(0, lambda m=msg: self.show_notification(m))
                                self.root.after(0, self.refresh_attendance_list)
                                self.root.after(0, self.update_stats)
                                self.root.after(0, self.update_today_count)
                        else:
                            color = (107, 99, 255)  # Purple for UNVERIFIED/UNKNOWN
                            status_text = "NOT VERIFIED"
                        
                        # Draw rectangle with thicker border for verified
                        thickness = 3 if is_verified else 2
                        cv2.rectangle(frame, (left, top), (right, bottom), color, thickness)
                        
                        # Draw verification status at top
                        if is_verified:
                            label = f"{name} ({confidence:.0f}%)"
                            status_label = "OK " + status_text
                        else:
                            label = "UNKNOWN PERSON"
                            status_label = "X " + status_text
                        
                        # Main label at bottom
                        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                        cv2.rectangle(frame, (left, bottom), (left + w + 10, bottom + 25), color, -1)
                        cv2.putText(frame, label, (left + 5, bottom + 18),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                        
                        # Status label at top
                        (sw, sh), _ = cv2.getTextSize(status_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(frame, (left, top - 22), (left + sw + 10, top), color, -1)
                        cv2.putText(frame, status_label, (left + 5, top - 6),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Convert and display
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                frame_tk = ImageTk.PhotoImage(image=frame_pil)
                
                self.root.after(0, self.update_canvas, frame_tk)
                time.sleep(0.03)
                
            except Exception as e:
                print(f"Camera error: {e}")
                time.sleep(0.1)
    
    def update_canvas(self, frame_tk):
        """Update canvas"""
        self.camera_canvas.delete('all')
        self.camera_canvas.create_image(FRAME_WIDTH//2, FRAME_HEIGHT//2, image=frame_tk)
        self.camera_canvas.image = frame_tk
    
    def toggle_recognition(self):
        """Toggle recognition"""
        if self.is_recognizing:
            self.is_recognizing = False
            self.recognition_badge.configure(text="● STANDBY", fg=COLORS['text_muted'])
            self.status_var.set("⏸ Recognition paused")
        else:
            if not self.is_camera_running:
                messagebox.showwarning("Warning", "Please start camera first")
                return
            self.is_recognizing = True
            self.recognition_badge.configure(text="● SCANNING", fg=COLORS['success'])
            self.status_var.set("🔍 Scanning faces... Attendance will be marked automatically")
    
    def show_notification(self, message):
        """Show notification"""
        self.status_var.set(f"✅ {message}")
    
    # ==================== REGISTRATION ====================
    
    def capture_and_register(self):
        """Capture and register face"""
        name = self.name_entry.get().strip()
        
        if not name:
            messagebox.showwarning("Warning", "Please enter a name")
            return
        
        if self.current_frame is None:
            messagebox.showwarning("Warning", "Please start camera first")
            return
        
        success, message = self.face_manager.register_face(self.current_frame, name)
        
        if success:
            # Auto mark attendance when face is captured/registered
            self.attendance_manager.mark_attendance(name, 100.0)
            self.reg_status_var.set(f"✅ {message}")
            self.name_entry.delete(0, tk.END)
            self.update_face_count()
            self.refresh_faces_list()
            self.refresh_attendance_list()
            messagebox.showinfo("Success", f"{message}\n✓ Attendance marked automatically!")
        else:
            self.reg_status_var.set(f"❌ {message}")
            messagebox.showerror("Error", message)
    
    def upload_and_register(self):
        """Upload and register face"""
        name = self.name_entry.get().strip()
        
        if not name:
            messagebox.showwarning("Warning", "Please enter a name")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select Face Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        image = cv2.imread(file_path)
        if image is None:
            messagebox.showerror("Error", "Could not read image")
            return
        
        success, message = self.face_manager.register_face(image, name)
        
        if success:
            # Auto mark attendance when face is uploaded/registered
            self.attendance_manager.mark_attendance(name, 100.0)
            self.reg_status_var.set(f"✅ {message}")
            self.name_entry.delete(0, tk.END)
            self.update_face_count()
            self.refresh_faces_list()
            self.refresh_attendance_list()
            messagebox.showinfo("Success", f"{message}\n✓ Attendance marked automatically!")
        else:
            self.reg_status_var.set(f"❌ {message}")
            messagebox.showerror("Error", message)
    
    # ==================== ATTENDANCE ====================
    
    def refresh_attendance_list(self):
        """Refresh attendance list"""
        for item in self.attendance_tree.get_children():
            self.attendance_tree.delete(item)
        
        records = self.attendance_manager.get_today_attendance()
        
        for record in records:
            self.attendance_tree.insert('', tk.END, values=(
                record.get('Name', ''),
                record.get('Time', ''),
                record.get('Confidence', '')
            ))
        
        self.update_stats()
        self.update_today_count()
    
    # ==================== MANAGE FACES ====================
    
    def refresh_faces_list(self):
        """Refresh faces list"""
        self.faces_listbox.delete(0, tk.END)
        
        faces = self.face_manager.get_registered_faces()
        for i, name in enumerate(faces, 1):
            present = " ✓" if self.attendance_manager.is_present_today(name) else ""
            self.faces_listbox.insert(tk.END, f"  {i}. {name}{present}")
        
        self.update_face_count()
    
    def delete_selected_face(self):
        """Delete selected face"""
        selection = self.faces_listbox.curselection()
        
        if not selection:
            messagebox.showwarning("Warning", "Select a face to delete")
            return
        
        selected_text = self.faces_listbox.get(selection[0])
        name = selected_text.split(". ", 1)[1].replace(" ✓", "").strip()
        
        if messagebox.askyesno("Confirm", f"Delete '{name}'?"):
            success, message = self.face_manager.remove_face(name)
            
            if success:
                messagebox.showinfo("Success", message)
                self.refresh_faces_list()
            else:
                messagebox.showerror("Error", message)
    
    # ==================== REPORTS ====================
    
    def view_date_attendance(self):
        """View attendance for date"""
        date_str = self.date_entry.get().strip()
        
        try:
            datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            messagebox.showerror("Error", "Invalid date format")
            return
        
        records = self.attendance_manager.get_attendance_by_date(date_str)
        
        self.report_text.delete(1.0, tk.END)
        
        if not records:
            self.report_text.insert(tk.END, f"No records found for {date_str}")
            return
        
        self.report_text.insert(tk.END, f"📅 Attendance Report: {date_str}\n")
        self.report_text.insert(tk.END, "━" * 40 + "\n\n")
        
        for i, record in enumerate(records, 1):
            self.report_text.insert(tk.END,
                f"{i}. {record.get('Name', 'Unknown')}\n"
                f"   Time: {record.get('Time', 'N/A')} | "
                f"Match: {record.get('Confidence', 'N/A')}\n\n"
            )
        
        self.report_text.insert(tk.END, f"━" * 40 + f"\nTotal Present: {len(records)}")
    
    def export_attendance(self):
        """Export to CSV"""
        file_path = filedialog.asksaveasfilename(
            title="Export Attendance",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialname=f"attendance_{date.today().strftime('%Y-%m-%d')}.csv"
        )
        
        if file_path:
            success, message = self.attendance_manager.export_to_csv(file_path)
            if success:
                messagebox.showinfo("Success", message)
            else:
                messagebox.showerror("Error", message)
    
    def export_attendance_excel(self):
        """Export attendance to Excel file"""
        file_path = filedialog.asksaveasfilename(
            title="Download Attendance as Excel",
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")],
            initialfile=f"attendance_{date.today().strftime('%Y-%m-%d')}.xlsx"
        )
        
        if file_path:
            success, message = self.attendance_manager.export_to_excel(file_path)
            if success:
                messagebox.showinfo("Success ✓", f"Excel file downloaded!\n\n{message}")
            else:
                messagebox.showerror("Error", message)
    
    def on_closing(self):
        """Handle close"""
        self.stop_camera()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
