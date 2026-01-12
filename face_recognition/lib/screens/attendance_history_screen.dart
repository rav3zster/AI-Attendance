import 'package:flutter/material.dart';
import '../models/attendance_record.dart';
import '../services/database_service.dart';
import '../widgets/attendance_list_item.dart';
import '../widgets/custom_tab_bar.dart';
import '../widgets/empty_state.dart';

class AttendanceHistoryScreen extends StatefulWidget {
  const AttendanceHistoryScreen({super.key});

  @override
  State<AttendanceHistoryScreen> createState() =>
      _AttendanceHistoryScreenState();
}

class _AttendanceHistoryScreenState extends State<AttendanceHistoryScreen> {
  List<AttendanceRecord> _allRecords = [];
  List<AttendanceRecord> _todayRecords = [];
  bool _isLoading = true;
  int _selectedTab = 0;

  @override
  void initState() {
    super.initState();
    _loadAttendanceData();
  }

  Future<void> _loadAttendanceData() async {
    setState(() => _isLoading = true);

    try {
      final allRecords = await DatabaseService().getAttendanceRecords(
        limit: 100,
      );
      final todayRecords = await DatabaseService().getTodayAttendance();

      setState(() {
        _allRecords = allRecords;
        _todayRecords = todayRecords;
        _isLoading = false;
      });
    } catch (e) {
      setState(() => _isLoading = false);
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Error loading attendance: $e')));
      }
    }
  }

  String _formatDateTime(DateTime dateTime) {
    final now = DateTime.now();
    final today = DateTime(now.year, now.month, now.day);
    final recordDate = DateTime(dateTime.year, dateTime.month, dateTime.day);

    String dateStr;
    if (recordDate == today) {
      dateStr = 'Today';
    } else if (recordDate == today.subtract(const Duration(days: 1))) {
      dateStr = 'Yesterday';
    } else {
      dateStr = '${dateTime.day}/${dateTime.month}/${dateTime.year}';
    }

    final timeStr =
        '${dateTime.hour.toString().padLeft(2, '0')}:'
        '${dateTime.minute.toString().padLeft(2, '0')}';

    return '$dateStr at $timeStr';
  }

  Widget _buildAttendanceList(List<AttendanceRecord> records) {
    if (records.isEmpty) {
      return const EmptyState(
        icon: Icons.history,
        message: 'No attendance records found',
      );
    }

    return ListView.builder(
      itemCount: records.length,
      itemBuilder: (context, index) {
        final record = records[index];
        return AttendanceListItem(
          key: ValueKey(record.id ?? index),
          record: record,
          formatter: _formatDateTime,
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Attendance History'),
        centerTitle: true,
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _loadAttendanceData,
          ),
        ],
      ),
      body: _isLoading
          ? const Center(child: CircularProgressIndicator())
          : Column(
              children: [
                // Tab bar
                Padding(
                  padding: const EdgeInsets.all(16),
                  child: CustomTabBar(
                    tabs: [
                      TabItem(label: 'Today (${_todayRecords.length})'),
                      TabItem(label: 'All Records (${_allRecords.length})'),
                    ],
                    selectedIndex: _selectedTab,
                    onTabSelected: (index) =>
                        setState(() => _selectedTab = index),
                  ),
                ),

                // Content
                Expanded(
                  child: _selectedTab == 0
                      ? _buildAttendanceList(_todayRecords)
                      : _buildAttendanceList(_allRecords),
                ),
              ],
            ),
    );
  }
}
