import 'dart:io';
import 'package:flutter/material.dart';
import '../models/person.dart';
import '../services/database_service.dart';
import '../widgets/person_list_item.dart';
import '../widgets/empty_state.dart';
import 'person_registration_screen.dart';

class RegisteredPersonsScreen extends StatefulWidget {
  const RegisteredPersonsScreen({super.key});

  @override
  State<RegisteredPersonsScreen> createState() =>
      _RegisteredPersonsScreenState();
}

class _RegisteredPersonsScreenState extends State<RegisteredPersonsScreen> {
  List<Person> _persons = [];
  bool _isLoading = true;

  @override
  void initState() {
    super.initState();
    _loadPersons();
  }

  Future<void> _loadPersons() async {
    setState(() => _isLoading = true);

    try {
      final persons = await DatabaseService().getAllPersons();
      setState(() {
        _persons = persons;
        _isLoading = false;
      });
    } catch (e) {
      setState(() => _isLoading = false);
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Error loading persons: $e')));
      }
    }
  }

  Future<void> _deletePerson(Person person) async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Delete Person'),
        content: Text('Are you sure you want to delete ${person.name}?'),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(context, false),
            child: const Text('Cancel'),
          ),
          TextButton(
            onPressed: () => Navigator.pop(context, true),
            style: TextButton.styleFrom(foregroundColor: Colors.red),
            child: const Text('Delete'),
          ),
        ],
      ),
    );

    if (confirmed == true) {
      try {
        await DatabaseService().deletePerson(person.id!);
        // Delete image file
        final imageFile = File(person.imagePath);
        if (await imageFile.exists()) {
          await imageFile.delete();
        }
        _loadPersons();
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('Person deleted successfully')),
          );
        }
      } catch (e) {
        if (mounted) {
          ScaffoldMessenger.of(
            context,
          ).showSnackBar(SnackBar(content: Text('Error deleting person: $e')));
        }
      }
    }
  }

  Future<void> _addPerson() async {
    final result = await Navigator.push<bool>(
      context,
      MaterialPageRoute(builder: (context) => const PersonRegistrationScreen()),
    );

    if (result == true) {
      _loadPersons();
    }
  }

  String _formatDate(DateTime dateTime) {
    return '${dateTime.day}/${dateTime.month}/${dateTime.year}';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Registered Persons'),
        centerTitle: true,
        actions: [
          IconButton(icon: const Icon(Icons.refresh), onPressed: _loadPersons),
        ],
      ),
      body: _isLoading
          ? const Center(child: CircularProgressIndicator())
          : _persons.isEmpty
          ? EmptyState(
              icon: Icons.people,
              message: 'No persons registered yet',
              actionLabel: 'Register First Person',
              onAction: _addPerson,
            )
          : ListView.builder(
              padding: const EdgeInsets.all(16),
              itemCount: _persons.length,
              itemBuilder: (context, index) {
                final person = _persons[index];
                return PersonListItem(
                  key: ValueKey(person.id),
                  person: person,
                  onDelete: () => _deletePerson(person),
                  dateFormatter: _formatDate,
                );
              },
            ),
      floatingActionButton: FloatingActionButton(
        onPressed: _addPerson,
        child: const Icon(Icons.person_add),
      ),
    );
  }
}
