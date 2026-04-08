"""
Attendance Manager Module
Handles attendance recording, CSV operations, and duplicate prevention
"""

import os
import csv
from datetime import datetime, date
from config import ATTENDANCE_DIR, ATTENDANCE_COOLDOWN_SECONDS


class AttendanceManager:
    """
    Manages attendance operations including:
    - Recording attendance
    - Preventing duplicate entries
    - Generating reports
    - Managing CSV files
    """
    
    def __init__(self):
        self.last_attendance_time = {}  # Track last attendance time per person
        self.today_attendance = set()  # Track today's attendance
        self.load_today_attendance()
    
    def get_today_file_path(self):
        """Get the CSV file path for today's attendance"""
        today = date.today().strftime("%Y-%m-%d")
        return os.path.join(ATTENDANCE_DIR, f"attendance_{today}.csv")
    
    def load_today_attendance(self):
        """Load today's attendance from CSV file"""
        file_path = self.get_today_file_path()
        self.today_attendance = set()
        
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        if 'Name' in row:
                            self.today_attendance.add(row['Name'])
                print(f"Loaded {len(self.today_attendance)} attendance records for today")
            except Exception as e:
                print(f"Error loading today's attendance: {e}")
    
    def can_mark_attendance(self, name):
        """
        Check if attendance can be marked for a person
        
        Args:
            name: Name of the person
            
        Returns:
            tuple: (can_mark: bool, reason: str)
        """
        # Check if already marked today
        if name in self.today_attendance:
            return False, f"{name} already marked present today"
        
        # Check cooldown period (prevents rapid duplicate detections)
        current_time = datetime.now()
        if name in self.last_attendance_time:
            time_diff = (current_time - self.last_attendance_time[name]).total_seconds()
            if time_diff < ATTENDANCE_COOLDOWN_SECONDS:
                remaining = ATTENDANCE_COOLDOWN_SECONDS - time_diff
                return False, f"Please wait {remaining:.1f} seconds"
        
        return True, "Can mark attendance"
    
    def mark_attendance(self, name, confidence=0.0):
        """
        Mark attendance for a person
        
        Args:
            name: Name of the person
            confidence: Face recognition confidence percentage
            
        Returns:
            tuple: (success: bool, message: str)
        """
        # Check if can mark
        can_mark, reason = self.can_mark_attendance(name)
        if not can_mark:
            return False, reason
        
        try:
            file_path = self.get_today_file_path()
            current_time = datetime.now()
            
            # Check if file exists to determine if we need to write header
            file_exists = os.path.exists(file_path)
            
            # Prepare attendance data
            attendance_data = {
                'Name': name,
                'Date': current_time.strftime("%Y-%m-%d"),
                'Time': current_time.strftime("%H:%M:%S"),
                'Day': current_time.strftime("%A"),
                'Confidence': f"{confidence:.2f}%",
                'Status': 'Present'
            }
            
            # Write to CSV
            with open(file_path, 'a', newline='', encoding='utf-8') as f:
                fieldnames = ['Name', 'Date', 'Time', 'Day', 'Confidence', 'Status']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                
                if not file_exists:
                    writer.writeheader()
                
                writer.writerow(attendance_data)
            
            # Update tracking
            self.today_attendance.add(name)
            self.last_attendance_time[name] = current_time
            
            time_str = current_time.strftime("%H:%M:%S")
            return True, f"✓ {name} marked present at {time_str}"
            
        except Exception as e:
            return False, f"Error marking attendance: {str(e)}"
    
    def get_today_attendance(self):
        """
        Get today's attendance records
        
        Returns:
            list: List of attendance dictionaries
        """
        file_path = self.get_today_file_path()
        records = []
        
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    records = list(reader)
            except Exception as e:
                print(f"Error reading attendance: {e}")
        
        return records
    
    def get_attendance_by_date(self, target_date):
        """
        Get attendance records for a specific date
        
        Args:
            target_date: Date string in YYYY-MM-DD format or date object
            
        Returns:
            list: List of attendance dictionaries
        """
        if isinstance(target_date, date):
            date_str = target_date.strftime("%Y-%m-%d")
        else:
            date_str = target_date
        
        file_path = os.path.join(ATTENDANCE_DIR, f"attendance_{date_str}.csv")
        records = []
        
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    records = list(reader)
            except Exception as e:
                print(f"Error reading attendance: {e}")
        
        return records
    
    def get_all_attendance_files(self):
        """
        Get list of all attendance CSV files
        
        Returns:
            list: List of file names
        """
        files = []
        if os.path.exists(ATTENDANCE_DIR):
            files = [f for f in os.listdir(ATTENDANCE_DIR) if f.endswith('.csv')]
            files.sort(reverse=True)  # Most recent first
        return files
    
    def get_attendance_summary(self, start_date=None, end_date=None):
        """
        Get attendance summary for a date range
        
        Args:
            start_date: Start date (default: beginning of current month)
            end_date: End date (default: today)
            
        Returns:
            dict: Summary statistics
        """
        if end_date is None:
            end_date = date.today()
        if start_date is None:
            start_date = end_date.replace(day=1)
        
        summary = {}
        files = self.get_all_attendance_files()
        
        for file_name in files:
            # Extract date from filename
            try:
                file_date_str = file_name.replace("attendance_", "").replace(".csv", "")
                file_date = datetime.strptime(file_date_str, "%Y-%m-%d").date()
                
                if start_date <= file_date <= end_date:
                    records = self.get_attendance_by_date(file_date)
                    for record in records:
                        name = record.get('Name', 'Unknown')
                        if name not in summary:
                            summary[name] = {'total_days': 0, 'dates': []}
                        summary[name]['total_days'] += 1
                        summary[name]['dates'].append(file_date_str)
            except Exception as e:
                print(f"Error processing file {file_name}: {e}")
        
        return summary
    
    def is_present_today(self, name):
        """Check if a person is present today"""
        return name in self.today_attendance
    
    def get_today_count(self):
        """Get count of people present today"""
        return len(self.today_attendance)
    
    def export_to_csv(self, output_path, start_date=None, end_date=None):
        """
        Export attendance data to a single CSV file
        
        Args:
            output_path: Path for the output CSV file
            start_date: Start date
            end_date: End date
            
        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            if end_date is None:
                end_date = date.today()
            if start_date is None:
                start_date = end_date.replace(day=1)
            
            all_records = []
            files = self.get_all_attendance_files()
            
            for file_name in files:
                try:
                    file_date_str = file_name.replace("attendance_", "").replace(".csv", "")
                    file_date = datetime.strptime(file_date_str, "%Y-%m-%d").date()
                    
                    if start_date <= file_date <= end_date:
                        records = self.get_attendance_by_date(file_date)
                        all_records.extend(records)
                except:
                    continue
            
            if not all_records:
                return False, "No attendance records found for the specified date range"
            
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                fieldnames = ['Name', 'Date', 'Time', 'Day', 'Confidence', 'Status']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(all_records)
            
            return True, f"Exported {len(all_records)} records to {output_path}"
            
        except Exception as e:
            return False, f"Error exporting data: {str(e)}"
    
    def export_to_excel(self, output_path, start_date=None, end_date=None):
        """
        Export attendance data to an Excel file
        
        Args:
            output_path: Path for the output Excel file
            start_date: Start date
            end_date: End date
            
        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
            from openpyxl.utils import get_column_letter
            
            if end_date is None:
                end_date = date.today()
            if start_date is None:
                start_date = end_date.replace(day=1)
            
            all_records = []
            files = self.get_all_attendance_files()
            
            for file_name in files:
                try:
                    file_date_str = file_name.replace("attendance_", "").replace(".csv", "")
                    file_date = datetime.strptime(file_date_str, "%Y-%m-%d").date()
                    
                    if start_date <= file_date <= end_date:
                        records = self.get_attendance_by_date(file_date)
                        all_records.extend(records)
                except:
                    continue
            
            if not all_records:
                return False, "No attendance records found for the specified date range"
            
            # Create Excel workbook
            wb = Workbook()
            ws = wb.active
            ws.title = "Attendance Report"
            
            # Define styles
            header_font = Font(bold=True, color="FFFFFF", size=12)
            header_fill = PatternFill(start_color="6C63FF", end_color="6C63FF", fill_type="solid")
            header_alignment = Alignment(horizontal="center", vertical="center")
            thin_border = Border(
                left=Side(style='thin'),
                right=Side(style='thin'),
                top=Side(style='thin'),
                bottom=Side(style='thin')
            )
            
            # Headers
            headers = ['Name', 'Date', 'Time', 'Day', 'Confidence', 'Status']
            for col, header in enumerate(headers, 1):
                cell = ws.cell(row=1, column=col, value=header)
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = header_alignment
                cell.border = thin_border
            
            # Data rows
            for row, record in enumerate(all_records, 2):
                ws.cell(row=row, column=1, value=record.get('Name', ''))
                ws.cell(row=row, column=2, value=record.get('Date', ''))
                ws.cell(row=row, column=3, value=record.get('Time', ''))
                ws.cell(row=row, column=4, value=record.get('Day', ''))
                ws.cell(row=row, column=5, value=record.get('Confidence', ''))
                ws.cell(row=row, column=6, value=record.get('Status', ''))
                
                # Apply border to data cells
                for col in range(1, 7):
                    ws.cell(row=row, column=col).border = thin_border
                    ws.cell(row=row, column=col).alignment = Alignment(horizontal="center")
            
            # Adjust column widths
            column_widths = [20, 15, 12, 12, 12, 12]
            for i, width in enumerate(column_widths, 1):
                ws.column_dimensions[get_column_letter(i)].width = width
            
            # Save workbook
            wb.save(output_path)
            
            return True, f"Exported {len(all_records)} records to {output_path}"
            
        except ImportError:
            return False, "openpyxl not installed. Run: pip install openpyxl"
        except Exception as e:
            return False, f"Error exporting to Excel: {str(e)}"
